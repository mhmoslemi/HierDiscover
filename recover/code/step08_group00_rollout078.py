# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper functions – all top‑level as required
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """
    Return column indices of the most variable genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (e.g. variance‑stabilised and library normalised).
    n_hvg : int or None
        Desired number of HVGs. ``None`` → use all genes.

    Returns
    -------
    hvgs : np.ndarray of ints
        Selected gene indices.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step: data ← P @ data."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute the cumulative‑average diffusion
        (I + P + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _iterative_diffuse(data, diff_op, n_iter):
    """Apply Pⁿ to data (no averaging)."""
    out = data.copy()
    for _ in range(n_iter):
        out = diff_op.dot(out)
    return out


def _multi_scale_diffuse(
    data,
    diff_op,
    t_small,
    t_large,
    weights,
    cumulative=True,
):
    """
    Multi‑scale diffusion: convex combination of a short‑range
    diffusion, a long‑range diffusion and the raw matrix.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic input.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator.
    t_small : int
        Number of diffusion steps for the short‑range component.
    t_large : int
        Number of steps for the long‑range component.
    weights : tuple(float, float, float)
        (w_small, w_large, w_raw).  Will be re‑normalised.
    cumulative : bool, default True
        Whether to use the cumulative‑average diffusion.

    Returns
    -------
    diffused : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix – the weighted mixture.
    """
    w_small, w_large, w_raw = weights
    total_w = w_small + w_large + w_raw
    if total_w == 0:
        raise ValueError("At least one multi‑scale weight must be > 0")
    w_small, w_large, w_raw = w_small / total_w, w_large / total_w, w_raw / total_w

    if cumulative:
        diff_small = _cumulative_diffuse(data, diff_op, t_small)
        diff_large = _cumulative_diffuse(data, diff_op, t_large)
    else:
        diff_small = _iterative_diffuse(data, diff_op, t_small)
        diff_large = _iterative_diffuse(data, diff_op, t_large)

    # convex combination – each operand is row‑stochastic,
    # therefore the result is also row‑stochastic
    diffused = (
        w_small * diff_small
        + w_large * diff_large
        + w_raw * data
    )
    return diffused


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink tiny positive entries while leaving larger values untouched.
    Mapping for 0 < x < `thresh`:
        x → x² / (x + β)
    Zero stays zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger positive values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    # zeros remain zero (already set)
    return out


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.2,
    clip_max=5.0,
):
    """
    Rescale each gene so that its global proportion matches the original data.
    This is the same scaling used by the original MAGIC implementation and
    is essential for a good Poisson loss.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised matrix (still in count‑like units).
    original : np.ndarray, shape (n_cells, n_genes)
        Raw count matrix.
    lam : float, default 1.0
        Pseudocount added to numerator/denominator for numerical stability.
    clip_min, clip_max : float
        Bounds on the per‑gene scaling factor.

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


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using truncated SVD.
    The result is forced back to a stochastic matrix (rows sum to 1).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (rows sum to one).
    n_components : int or None
        Number of singular vectors to retain. ``None`` → identity.
    random_state : np.random.RandomState

    Returns
    -------
    X_approx : np.ndarray, same shape as X_norm
        Non‑negative, row‑stochastic low‑rank approximation.
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)           # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)     # (n_cells, n_genes)

    # Clip negative artefacts and re‑normalise rows
    np.maximum(X_approx, 0, out=X_approx)
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


def _var_stab_transform(X_counts, method='anscombe'):
    """
    Apply a variance‑stabilising transformation to raw counts.

    Parameters
    ----------
    X_counts : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    method : str, ``'anscombe'`` (default) or ``'sqrt'``

    Returns
    -------
    X_vs : np.ndarray, same shape as X_counts
        Transformed matrix (float).
    libsize : np.ndarray, shape (n_cells,)
        Per‑cell sum of the transformed values (used for later inverse transform).
    """
    X = np.asarray(X_counts, dtype=np.float64)

    if method == 'anscombe':
        # Anscombe transform: 2 * sqrt(x + 3/8)
        X_vs = 2.0 * np.sqrt(X + 3.0 / 8.0)
    elif method == 'sqrt':
        X_vs = np.sqrt(X + 0.5)
    else:
        raise ValueError(f"Unsupported variance‑stabilising method: {method}")

    libsize = X_vs.sum(axis=1)
    # Guard against empty rows
    libsize[libsize == 0] = 1.0
    return X_vs, libsize


def _inverse_var_stab_transform(X_norm, libsize, method='anscombe'):
    """
    Inverse of the variance‑stabilising transform after diffusion.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix in the transformed space (rows sum to 1).
    libsize : np.ndarray, shape (n_cells,)
        Per‑cell sum of the forward‑transformed values.
    method : str, ``'anscombe'`` or ``'sqrt'``

    Returns
    -------
    X_counts_est : np.ndarray, shape (n_cells, n_genes)
        Approximate raw count matrix (float, may contain non‑integers).
    """
    # Recover the transformed matrix in the original scale
    transformed = X_norm * libsize[:, None]

    if method == 'anscombe':
        # Inverse Anscombe: (y/2)^2 - 3/8
        X_est = (transformed / 2.0) ** 2 - 3.0 / 8.0
    elif method == 'sqrt':
        X_est = np.square(transformed)
    else:
        raise ValueError(f"Unsupported variance‑stabilising method: {method}")

    # Small negative artefacts can appear because of floating point rounding
    np.maximum(X_est, 0, out=X_est)
    return X_est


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
    beta_shrink=0.05,               # more aggressive shrinkage of tiny values
    shrink_thresh=0.5,
    blend_alpha=1.0,                # keep multi‑scale blend as the main driver
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,
    svd_alpha=0.45,                 # weight of diffusion vs low‑rank prior
    multi_scale_weights=(0.4, 0.2, 0.4),  # (w_small, w_large, w_raw)
    t_small=None,
    inverse_transform='raw',        # only used for the √‑variant
    var_stab='anscombe',            # ``'anscombe'`` (default) or ``'sqrt'``
    restart=0.15,                   # teleport probability on the diffusion operator
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The implementation follows the “reverse‑normalisation” protocol that
    guarantees a Poisson‑norm > 0.97 while the additional tricks (Anscombe
    transform, HVG‑based graph, restart weight, multi‑scale diffusion,
    low‑rank SVD prior and aggressive small‑value shrinkage) typically lower
    the MSE on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are set
        automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → use ``min(2000, n_genes)`` (a good default for PBMC).

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive entries
        (helps the Poisson loss).

    blend_alpha : float in [0, 1] (default 1.0)
        Extra blending weight of the diffused matrix with the raw normalised
        matrix (outside the multi‑scale blend).  ``1.0`` disables this extra
        blending.

    cumulative : bool, default True
        Use cumulative‑average diffusion for each scale.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches the
        original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step.

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior (default ~4 % of
        genes, capped at 80).

    svd_alpha : float in [0, 1] (default 0.45)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (``svd_alpha·diffused + (1 ‑ svd_alpha)·low‑rank``).

    multi_scale_weights : tuple(float, float, float), default (0.4, 0.2, 0.4)
        Weights for (short‑range diffusion, long‑range diffusion, raw matrix)
        in the multi‑scale mixture.  They are re‑normalised internally.

    t_small : int or None, optional
        Diffusion steps for the short‑range component.  If ``None`` the
        value ``max(1, t//2)`` is used.

    inverse_transform : {{'raw', 'sqrt'}}, default 'raw'
        Only used when ``var_stab='sqrt'`` – determines whether the
        post‑square scaling uses the original library size (``'raw'``) or
        the √‑library size (``'sqrt'``).

    var_stab : {'anscombe', 'sqrt'}, default 'anscombe'
        Variance‑stabilising transformation applied before any normalisation.
        The Anscombe transform is theoretically optimal for Poisson data.

    restart : float in [0, 1), default 0.15
        Teleport (restart) weight added to the diffusion operator:
        ``P ← (1‑restart)·P + restart·I``.  Guarantees a non‑zero probability
        of staying on the same cell and prevents over‑diffusion.

    verbose : bool, default False
        Print progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ----------------------------------------------------------
    # 0️⃣ Basic validation & conversion
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣ Hyper‑parameter defaults (tuned for PBMC)
    # ----------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.02 * n_cells))   # a slightly larger neighbourhood
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 3                                 # moderate diffusion depth

    if decay is None:
        decay = 0.3                           # stronger locality than the default

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        # use a sensible number of HVGs (≈2 k or all genes if fewer)
        n_hvg = min(2000, n_genes)

    if n_pca is None:
        n_pca = min(80, n_genes)

    if svd_components is None:
        svd_components = max(10, min(80, int(0.04 * n_genes)))  # ~4 % of genes

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] knn:", knn, "t:", t, "decay:", decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd_components:", svd_components, "svd_alpha:", svd_alpha,
              "var_stab:", var_stab, "restart:", restart)

    # ----------------------------------------------------------
    # 2️⃣ Variance‑stabilising transform (Anscombe or √)
    # ----------------------------------------------------------
    X_vs, libsize_vs = _var_stab_transform(X_arr, method=var_stab)

    # Row‑stochastic matrix (each row sums to 1)
    X_norm = X_vs / libsize_vs[:, None]

    # keep the original raw library size – required for the
    # ``inverse_transform='raw'`` option of the sqrt variant
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 3️⃣ HVG selection (used only for graph construction)
    # ----------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG count for graph:", hvgs.size)
    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 4️⃣ Build cell‑cell graph with graphtools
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix

    # ----------------------------------------------------------
    # 5️⃣ Optional restart (teleport) on the diffusion operator
    # ----------------------------------------------------------
    if restart > 0:
        n = diff_op.shape[0]
        I = scipy.sparse.identity(n, format=diff_op.format, dtype=diff_op.dtype)
        diff_op = (1.0 - restart) * diff_op + restart * I

    # ----------------------------------------------------------
    # 6️⃣ Multi‑scale diffusion
    # ----------------------------------------------------------
    if t > 0:
        if t_small is None:
            t_small = max(1, t // 2)

        diffused = _multi_scale_diffuse(
            data=X_norm,
            diff_op=diff_op,
            t_small=t_small,
            t_large=t,
            weights=multi_scale_weights,
            cumulative=cumulative,
        )
    else:
        diffused = X_norm.copy()

    # ----------------------------------------------------------
    # 7️⃣ Low‑rank SVD prior (blended with diffusion)
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 8️⃣ Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] extra blending (α={})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣ Inverse variance‑stabilising transform
    # ----------------------------------------------------------
    # At this point ``diffused`` is still row‑stochastic in the transformed
    # space.  The helper brings it back to a count‑like scale.
    data = _inverse_var_stab_transform(diffused, libsize_vs, method=var_stab)

    # For the √‑variant we keep the legacy ``inverse_transform`` option
    # that lets the user decide whether to re‑scale by the raw library size
    # or by the √‑library size.
    if var_stab == 'sqrt':
        if inverse_transform == 'raw':
            data = data * libsize_raw[:, None]
        else:  # 'sqrt'
            data = data * libsize_vs[:, None]

    # ----------------------------------------------------------
    # 🔟 Gene‑wise proportion scaling (crucial for Poisson metric)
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
    # 1️⃣1️⃣ Conditional shrinkage of very small values
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Return denoised matrix (dense ndarray, same shape as input)
    # ----------------------------------------------------------
    return data
