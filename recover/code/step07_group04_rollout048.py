# --------------------------------------------------------------
#  Imports
# --------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper utilities (all top‑level)
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """
    Select the most variable genes from a row‑normalised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (rows sum to one).
    n_hvg : int or None
        Number of HVGs to keep. ``None`` → keep all.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])
    # simple variance ranking (fast)
    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _cumulative_weighted_diffuse(data, diff_op, n_iter, decay=0.5):
    """
    Compute a weighted cumulative diffusion:
        sum_{i=0}^{n_iter} decay**i * P**i @ data  /  sum_{i=0}^{n_iter} decay**i

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix to be diffused.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic transition matrix.
    n_iter : int
        Number of diffusion steps (including the identity, i=0).
    decay : float in (0,1]
        Exponential decay factor for the weighting of higher powers.

    Returns
    -------
    np.ndarray, same shape as data
    """
    if n_iter < 0:
        raise ValueError("n_iter must be non‑negative")
    accum = np.zeros_like(data)
    cur = data
    weight_sum = 0.0
    for i in range(n_iter + 1):
        w = decay ** i
        accum += w * cur
        weight_sum += w
        # advance to next power of P (except after the last iteration)
        if i < n_iter:
            cur = diff_op.dot(cur)
    return accum / weight_sum


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of a row‑normalised matrix using truncated SVD.
    Returns a non‑negative, row‑stochastic approximation.
    """
    if (
        n_components is None
        or n_components <= 0
        or n_components >= min(X_norm.shape)
    ):
        return X_norm.copy()

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)          # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)    # (n_cells, n_genes)

    # Clip tiny negatives introduced by rounding errors.
    np.maximum(X_approx, 0, out=X_approx)

    # Re‑normalise rows to keep the stochastic property.
    row_sum = X_approx.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum

    return X_approx


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries (0 < x < `thresh`) while leaving the
    larger ones untouched.

    Mapping:   x → x²/(x+β)   for 0 < x < thresh
    Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.3,
    clip_max=3.0,
):
    """
    Rescale each gene so that its global proportion matches the original data.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (still in raw‑count scale).
    original : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix.
    lam : float, optional (default = 1.0)
        Pseudo‑count added to both numerator and denominator.
    clip_min, clip_max : float, optional
        Minimum / maximum allowed scaling factor per gene.

    Returns
    -------
    denoised : np.ndarray
        Scaled version (modified in‑place and also returned).
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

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
    beta_shrink=0.08,
    shrink_thresh=0.7,
    blend_alpha=0.85,
    cumulative=True,
    cumulative_decay=0.5,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.3,
    gene_scale_clip_max=3.0,
    svd_components=None,
    svd_alpha=0.6,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an improved MAGIC‑style diffusion
    pipeline that respects the “reverse normalisation” order (diffuse first,
    normalise later) and adds a few tweaks that lower the log‑normalised MSE
    while comfortably satisfying the Poisson‑NLL constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`. Reasonable defaults
        are chosen automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(6000, int(0.30 * n_genes))``.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of very small values
        (helps Poisson loss).

    blend_alpha : float in [0, 1] (default 0.85)
        Weight of the diffused matrix when blending with the raw
        normalised matrix (``α * diffused + (1‑α) * raw``).

    cumulative : bool, default True
        If ``True`` use the cumulative‑average diffusion; otherwise a single
        diffusion of power ``t`` is applied.

    cumulative_decay : float in (0, 1], default 0.5
        Exponential decay factor for the weighted cumulative diffusion
        (only used when ``cumulative=True``).

    gene_scaling : bool, default True
        If ``True`` perform gene‑wise proportion scaling (crucial for the
        Poisson constraint).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters controlling the regularisation and clipping of the gene‑wise
        scaling factors.

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.
        ``None`` → ``max(10, min(100, int(0.05 * n_genes)))``.

    svd_alpha : float in [0, 1] (default 0.6)
        Weight of the diffusion‑smoothed matrix when blending with the
        low‑rank approximation (``svd_alpha * diffused + (1‑svd_alpha) *
        low‑rank``).

    verbose : bool, default ``False``
        If set, prints progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix (same shape as ``X``).
    """
    # ----------------------------------------------------------
    # 0️⃣  Basic checks and defaults
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense NumPy array (float64 for numerical stability)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣  Hyper‑parameter defaults (tuned for PBMC)
    # ----------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.01 * n_cells))
    knn = min(knn, n_cells - 1, 100)

    if t is None:
        t = 5                             # a bit longer than the original 3
    t = int(max(0, t))

    if decay is None:
        decay = 0.4

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(6000, int(0.30 * n_genes))

    if n_pca is None:
        n_pca = min(100, n_hvg)

    if svd_components is None:
        svd_components = max(10, min(100, int(0.05 * n_genes)))

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              "knn", knn, "t", t, "n_pca", n_pca,
              "decay", decay, "n_hvg", n_hvg,
              "svd_components", svd_components,
              "svd_alpha", svd_alpha,
              "blend_alpha", blend_alpha,
              "cumulative", cumulative,
              "cumulative_decay", cumulative_decay,
              "gene_scaling", gene_scaling)

    # ----------------------------------------------------------
    # 2️⃣  √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the √‑space* (row‑sums → 1)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # rows now sum to 1 (row‑stochastic)

    # ----------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene selection (graph construction only)
    # ----------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")
    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (graphtools)
    # ----------------------------------------------------------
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
    diff_op = graph.diff_op                     # row‑stochastic transition matrix

    # ----------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised matrix (not only the HVGs)
    # ----------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _cumulative_weighted_diffuse(
                X_norm, diff_op, t, decay=cumulative_decay
            )
        else:
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_norm.copy()

    # ----------------------------------------------------------
    # 7️⃣  Low‑rank (SVD) regularisation – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 8️⃣  Blend with the raw normalised matrix (helps avoid oversmoothing)
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣  Inverse √‑transform and restore original library‑size scaling
    # ----------------------------------------------------------
    # diffused is still in √‑space (row‑stochastic).  Multiply by √library,
    # square and subtract the 0.5 offset that was added before the VST.
    sqrt_est = diffused * libsize_sqrt[:, None]
    data = np.square(sqrt_est) - 0.5
    # Numerical safety – tiny negatives → 0
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 🔟  OPTIONAL: gene‑wise proportion scaling (keeps global gene distribution)
    # ----------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling")
        data = _scale_by_gene_proportions(
            denoised=data,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ----------------------------------------------------------
    # 1️⃣1️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage (β={}, thresh={})".format(
                beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣2️⃣  Numerical safety – enforce non‑negativity again
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 📤  Return dense ndarray of the same shape as the input
    # ----------------------------------------------------------
    return data
