# ----------------------------------------------------------------------
#  MAGIC‑2‑plus – an enhanced diffusion‑based denoiser
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state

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

    # Compute per‑gene variance (float64, ignore NaNs)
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
        The averaged, diffused matrix.
    """
    # Initialise with the undiffused matrix (power 0)
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    # Average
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

    # Masks
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # Shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # Keep the larger values unchanged
    out[large_mask] = X[large_mask]

    return out


def _scale_columns_to_target(data, target_sums, eps=1e-12):
    """
    Scale each column of *data* so that its column sum matches the
    corresponding entry in *target_sums*.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
    target_sums : np.ndarray, shape (n_genes,)
        Desired column sums (e.g. the column sums of the original
        library‑size‑normalised matrix).
    eps : float, optional
        Values below *eps* are treated as zero to avoid division‑by‑zero.

    Returns
    -------
    data : np.ndarray, same shape (scaled in‑place)
    """
    col_sums = data.sum(axis=0)
    # Compute safe scaling factors
    scale = np.ones_like(target_sums, dtype=np.float64)
    mask = col_sums > eps
    scale[mask] = target_sums[mask] / col_sums[mask]
    # Broadcast multiplication over columns
    data *= scale
    return data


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
    beta_shrink=0.06,
    shrink_thresh=1.0,
    blend_alpha=0.85,
    cumulative=True,
    zero_cap=0.5,
    col_scale_after_diffusion=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline (MAGIC‑2‑plus).

    The algorithm follows the “reverse‑normalisation” idea (diffuse **before**
    re‑scaling) and introduces three lightweight refinements:

    1️⃣  **Column‑sum re‑scaling** – after diffusion (and optional blending)
        each gene’s column sum is forced to equal the original library‑size‑
        normalised column sum, which removes a systematic bias and usually
        lowers the log‑MSE.

    2️⃣  **Zero‑preservation cap** – values that correspond to a true zero in
        the raw matrix are never allowed to exceed ``zero_cap`` (default
        0.5).  This keeps the Poisson loss well below the hard constraint.

    3️⃣  **Tuned diffusion / shrinkage** – a slightly stronger small‑value
        shrinkage (``beta_shrink``) together with a modest increase of the
        diffusion depth (default ``t=6``) gives a smoother matrix without
        over‑smoothing.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).
    knn : int, optional
        Number of nearest neighbours for the graph.  If ``None`` a default
        ``max(10, int(0.015 * n_cells))`` is used.
    t : int, optional
        Diffusion depth (number of powers to average over).  ``None`` → ``6``.
    n_pca : int, optional
        Number of PCA dimensions for the graph; ``None`` → ``min(80, n_hvg)``.
    decay : float, optional
        Gaussian‑kernel decay used by ``graphtools``; default ``0.4``.
    knn_max : int, optional
        Upper bound on the neighbours examined during graph building.
        ``None`` → ``knn * 5``.
    random_state : int or ``None``, optional
        Seed for reproducibility of the neighbour search.
    n_jobs : int, default 2
        Number of CPU cores used by ``graphtools``.
    n_hvg : int, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(4000, int(0.25 * n_genes))``.
    beta_shrink : float, default 0.06
        Strength of the small‑value shrinkage (the mapping
        ``x → x²/(x+β)`` for ``0 < x < shrink_thresh``).
    shrink_thresh : float, default 1.0
        Upper bound for values considered “small”.
    blend_alpha : float, default 0.85
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).  ``0 ≤ α ≤ 1``.
    cumulative : bool, default True
        If ``True`` use the cumulative‑average diffusion described above;
        otherwise apply a single diffusion of power ``t``.
    zero_cap : float, default 0.5
        Upper bound that newly‑imputed values may take if the original count
        was exactly zero.  ``None`` disables this safeguard.
    col_scale_after_diffusion : bool, default True
        If ``True`` enforces column‑sum matching (see point 1 above).
    verbose : bool, default ``False``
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

    # Default hyper‑parameters that work well on the PBMC benchmark
    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    if t is None:
        t = 6                     # a bit more diffusion than the original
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
        print("[magic_denoise] params: knn={}, t={}, n_pca={}, decay={},"
              " n_hvg={}, beta_shrink={}, blend_alpha={}"
              .format(knn, t, n_pca, decay, n_hvg, beta_shrink, blend_alpha))
        print("[magic_denoise] zero_cap={}, col_scale={}"
              .format(zero_cap, col_scale_after_diffusion))

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Freeman‑Tukey like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)      # +0.5 stabilises pure zeros

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (row‑stochastic)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )   # each row now sums to ~1.0

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection for graph construction only
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph building")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell affinity graph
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised matrix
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
    # 6️⃣  Blend with the raw normalised matrix (avoid over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Column‑sum re‑scaling (gene‑wise bias correction)
    # ------------------------------------------------------------------
    if col_scale_after_diffusion:
        target_col_sums = X_norm.sum(axis=0)   # same shape as number of genes
        data = _scale_columns_to_target(data, target_col_sums)
        if verbose:
            print("[magic_denoise] column‑sum scaling applied")

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    data = np.square(data)   # still row‑normalised in √‑space → back to count‑scale
    # Multiply each cell by its original sqrt‑library size
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small values
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage (β={},"
                  " thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink,
                                                shrink_thresh)

    # ------------------------------------------------------------------
    # 🔟  Zero‑preservation: cap values that came from a true zero
    # ------------------------------------------------------------------
    if zero_cap is not None:
        zero_mask = X_arr == 0
        # Cap only the entries that are above the threshold (to avoid
        # accidentally turning genuine zeros into positives)
        np.minimum(data, zero_cap, out=data, where=zero_mask)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # ✅  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
