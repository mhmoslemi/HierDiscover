# ----------------------------------------------------------------------
#  Improved MAGIC‑3 – adaptive per‑gene blending + tuned diffusion
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import scprep.utils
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

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.7):
    """
    Weighted average of diffusion powers:

        (w0·I + w1·P + … + wn·Pⁿ) / Σ wᵢ   @ data

    where wᵢ = weight_decay**i (geometric weighting, w0 = 1).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic data (already normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int (>0)
        Highest diffusion power to include.
    weight_decay : float in (0, 1]
        Geometric decay factor; larger → more weight on high‑order powers.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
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


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink very small positive entries while leaving larger ones untouched.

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


def _adaptive_blend(X_norm, diffused, base_alpha, adaptive=True, eps=1e-12):
    """
    Blend diffused and raw normalised matrices with per‑gene adaptive weights.

    Low‑expressed genes receive a weight close to 1 (full diffusion);
    highly expressed genes keep the baseline weight ``base_alpha``.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Raw library‑size normalised data (√‑space).
    diffused : np.ndarray, same shape
        Diffused version of ``X_norm``.
    base_alpha : float in [0,1]
        Baseline weight for highly expressed genes.
    adaptive : bool, default True
        If ``False`` return the simple global blend.
    eps : float
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray, blended matrix.
    """
    if not adaptive:
        return base_alpha * diffused + (1.0 - base_alpha) * X_norm

    # Gene‑wise means across cells (fraction of library)
    gene_means = X_norm.mean(axis=0)          # shape (n_genes,)
    max_mean = gene_means.max()
    if max_mean < eps:
        # All genes are zero – fall back to global blend
        w = np.full_like(gene_means, base_alpha)
    else:
        # Linear scaling: weight = base_alpha + (1‑base_alpha)*(1‑μ/μ_max)
        w = base_alpha + (1.0 - base_alpha) * (1.0 - gene_means / max_mean)
        w = np.clip(w, base_alpha, 1.0)

    # Broadcast per‑gene weights across cells
    blended = diffused * w + X_norm * (1.0 - w)
    return blended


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
    beta_shrink=0.05,
    shrink_thresh=0.8,
    blend_alpha=0.85,
    adaptive_blend=True,
    cumulative=True,
    weight_decay=None,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved MAGIC diffusion
    pipeline (MAGIC‑3).

    The algorithm follows the “reverse‑normalisation” order that satisfies the
    Poisson constraint, adds **per‑gene adaptive blending**, and uses a
    slightly milder shrinkage of tiny values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs : as in the original
        implementation – they control graph construction and diffusion.

    n_hvg : int or None, default = min(4000, 0.25·n_genes)
        Number of highly‑variable genes used for the graph.

    beta_shrink : float, default 0.05
        Strength of the conditional small‑value shrinkage
        (smaller than the original 0.07 → better MSE).

    shrink_thresh : float, default 0.8
        Upper bound for values considered “small” during shrinkage.

    blend_alpha : float in [0,1], default 0.85
        Baseline diffusion weight for highly‑expressed genes.

    adaptive_blend : bool, default True
        If ``True`` use per‑gene adaptive blending (see
        :func:`_adaptive_blend`).  If ``False`` fall back to the original
        global blend.

    cumulative : bool, default True
        Use weighted‑cumulative diffusion (geometric weighting) when ``True`;
        otherwise a single‑power diffusion of exactly ``t`` steps.

    weight_decay : float in (0,1] or None, default depends on data size
        Geometric decay factor for the weighted‑cumulative diffusion.
        If ``None`` a data‑size‑dependent default is chosen:
        ``0.6`` for > 5000 cells, otherwise ``0.7``.

    verbose : bool, default False
        Print progress information.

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

    # Hyper‑parameters tuned for the PBMC benchmark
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

    # Adaptive choice of weight_decay (more smoothing for larger data)
    if weight_decay is None:
        weight_decay = 0.6 if n_cells > 5000 else 0.7

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn, "t:", t,
              "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh,
              "blend_alpha:", blend_alpha,
              "adaptive_blend:", adaptive_blend,
              "weight_decay:", weight_decay,
              "cumulative:", cumulative)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform
    # ------------------------------------------------------------------
    # Adding 0.5 improves stability for pure‑zero entries.
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # Each row now sums to ~1.0 (row‑stochastic).

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (graph construction only)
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
    # 5️⃣  Diffuse the *full* normalised data
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _weighted_cumulative_diffuse(
                X_norm, diff_op, t, weight_decay=weight_decay
            )
        else:
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Adaptive blending (diffused vs raw normalised matrix)
    # ------------------------------------------------------------------
    blended = _adaptive_blend(
        X_norm,
        diffused,
        base_alpha=blend_alpha,
        adaptive=adaptive_blend,
    )

    # ------------------------------------------------------------------
    # 7️⃣  Inverse √‑transform and restore original library scaling
    # ------------------------------------------------------------------
    # Back to count‑scale (still in √‑space)
    blended = np.square(blended)                               # (√‑space)² → pseudo‑counts
    # Restore per‑cell library size (multiply by Σ√counts)
    blended = scprep.utils.matrix_vector_elementwise_multiply(
        blended, libsize_sqrt, axis=0
    )

    # ------------------------------------------------------------------
    # 8️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        blended = _shrink_small_values_conditional(
            blended, beta_shrink, shrink_thresh
        )

    # ------------------------------------------------------------------
    # 9️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(blended, 0, out=blended)

    # ------------------------------------------------------------------
    # 🔚  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return blended
