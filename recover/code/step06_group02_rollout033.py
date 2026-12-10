# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser
# --------------------------------------------------------------

# Required imports ------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper functions (all top‑level, as required)
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """
    Select the most variable genes from a row‑normalised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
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


def _diffuse_once(data, diff_op):
    """One diffusion step: multiply by the transition matrix."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute (I + P + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _weighted_cumulative_diffuse(data, diff_op, n_iter, weight_decay=0.15):
    """
    Weighted cumulative diffusion:
        Σ_{k=0}^{n_iter} w_k * P^k * data,
    where w_k ∝ exp(-weight_decay * k) and Σ w_k = 1.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix to be diffused.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P) from graphtools.
    n_iter : int
        Number of diffusion steps (t).
    weight_decay : float, default 0.15
        Exponential decay controlling how fast the weights drop.
        Smaller values → more emphasis on later steps.

    Returns
    -------
    out : np.ndarray, same shape as `data`
        Weighted diffusion result.
    """
    # Build normalised exponential weights
    ks = np.arange(n_iter + 1, dtype=np.float32)
    w = np.exp(-weight_decay * ks)
    w_sum = w.sum()
    if w_sum == 0:
        w[:] = 1.0 / (n_iter + 1)
    else:
        w /= w_sum

    cur = data
    out = cur * w[0]
    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        out += cur * w[i]
    return out


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Compute a low‑rank reconstruction of a row‑normalised matrix using
    truncated SVD and re‑normalise rows to sum to one.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (each row sums to 1).
    n_components : int or None
        Number of singular vectors to retain. ``None`` returns the input unchanged.
    random_state : np.random.RandomState
        Random state for reproducibility.

    Returns
    -------
    X_approx : np.ndarray, same shape as ``X_norm``
        Row‑normalised low‑rank approximation (non‑negative).
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)            # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)      # (n_cells, n_genes)

    np.maximum(X_approx, 0, out=X_approx)

    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping  x → x²/(x+β)  is applied.
    Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float32, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float32)

    # shrink small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.2,
    clip_max=5.0,
):
    """
    Rescale each gene so that its total count matches the original gene total.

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
    orig_gene_sum = original.sum(axis=0).astype(np.float32)
    den_gene_sum = denoised.sum(axis=0).astype(np.float32)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(X, **kwargs):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.

    The function follows the *reverse‑normalisation* recipe (diffuse in the
    sqrt‑space, invert the transform, then perform gene‑wise scaling).  In
    addition it introduces:

    * Anscombe variance‑stabilising transform.
    * Weighted cumulative diffusion (geometric weighting of diffusion steps).
    * Optional multi‑t ensembling (average of several diffusion times).
    * Tunable blending with a low‑rank SVD prior and with the raw normalised data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    **kwargs
        Hyper‑parameters – the most important ones are documented below.
        Unrecognised keywords are ignored (kept for backward compatibility).

    Important kwargs
    ----------------
    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Parameters forwarded to ``graphtools.Graph`` (see its documentation).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(6000, int(0.30 * n_genes))``.

    blend_alpha : float in [0, 1] (default 0.8)
        Weight of the diffused matrix when blended with the raw normalised matrix.

    svd_alpha : float in [0, 1] (default 0.4)
        Weight of the diffusion‑smoothed matrix when blending with the low‑rank SVD prior.

    svd_components : int or None
        Rank of the SVD prior (default: 5 % of genes, capped at 100, at least 10).

    beta_shrink, shrink_thresh
        Parameters of the conditional shrinkage of very small values.

    gene_scaling : bool (default True)
        Apply gene‑wise proportion scaling (crucial for low Poisson loss).

    weight_decay : float (default 0.15)
        Exponential decay used in the weighted cumulative diffusion.

    cumulative : bool (default False)
        If ``True`` use the original *un‑weighted* cumulative averaging
        instead of the weighted version.

    multi_t : bool (default False)
        If ``True`` average the diffusion result over several diffusion times
        (``t-2, t, t+2``) – useful when the optimal diffusion time is uncertain.

    verbose : bool (default False)
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ----------------------------------------------------------
    # 0️⃣  Extract hyper‑parameters (with sensible defaults)
    # ----------------------------------------------------------
    rnd = check_random_state(kwargs.get('random_state', None))

    # Core diffusion params -------------------------------------------------
    knn       = kwargs.get('knn', None)
    t         = int(kwargs.get('t', 6))
    n_pca     = kwargs.get('n_pca', None)
    decay     = kwargs.get('decay', None)
    knn_max   = kwargs.get('knn_max', None)
    n_jobs    = int(kwargs.get('n_jobs', 2))

    # Feature‑selection & low‑rank params -----------------------------------
    n_hvg     = kwargs.get('n_hvg', None)
    svd_components = kwargs.get('svd_components', None)
    svd_alpha = float(kwargs.get('svd_alpha', 0.4))

    # Blending & shrinkage ---------------------------------------------------
    blend_alpha   = float(kwargs.get('blend_alpha', 0.8))
    beta_shrink   = float(kwargs.get('beta_shrink', 0.07))
    shrink_thresh = float(kwargs.get('shrink_thresh', 1.0))

    # Gene‑wise scaling ------------------------------------------------------
    gene_scaling       = bool(kwargs.get('gene_scaling', True))
    gene_scal_lambda   = float(kwargs.get('gene_scal_lambda', 1.0))
    gene_scale_clip_min = float(kwargs.get('gene_scale_clip_min', 0.2))
    gene_scale_clip_max = float(kwargs.get('gene_scale_clip_max', 5.0))

    # Diffusion weighting -----------------------------------------------------
    cumulative   = bool(kwargs.get('cumulative', False))
    weight_decay = float(kwargs.get('weight_decay', 0.15))
    multi_t      = bool(kwargs.get('multi_t', False))
    t_offsets    = tuple(kwargs.get('t_offsets', (-2, 0, 2)))  # used only if multi_t

    verbose = bool(kwargs.get('verbose', False))

    # ----------------------------------------------------------------
    # 1️⃣  Load data, cast to float32 to keep memory footprint low
    # ----------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset is too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------------
    # 2️⃣  Hyper‑parameter defaults that depend on the data shape
    # ----------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None or t < 0:
        t = 6

    if decay is None:
        decay = 0.4

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(6000, int(0.30 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    if svd_components is None:
        svd_components = max(10, min(100, int(0.05 * n_genes)))

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] params:",
              f"knn={knn}, t={t}, n_pca={n_pca}, decay={decay}, knn_max={knn_max}",
              f"n_hvg={n_hvg}, svd_components={svd_components}, svd_alpha={svd_alpha}",
              f"blend_alpha={blend_alpha}, weight_decay={weight_decay}, cumulative={cumulative}",
              f"multi_t={multi_t}")

    # ----------------------------------------------------------------
    # 3️⃣  Anscombe variance‑stabilising transform  (sqrt(x + 3/8))
    # ----------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.375).astype(np.float32)

    # ----------------------------------------------------------------
    # 4️⃣  Library‑size normalisation *in the sqrt‑space* (row‑stochastic)
    # ----------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1, keepdims=True)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt  # each row now sums to 1

    # ----------------------------------------------------------------
    # 5️⃣  Highly‑variable‑gene selection (graph construction only)
    # ----------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print(f"[magic_denoise] selected {hvgs.size} HVGs for graph")

    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------------
    # 6️⃣  Build the cell‑cell graph (graphtools)
    # ----------------------------------------------------------------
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix (sparse)

    # ----------------------------------------------------------------
    # 7️⃣  Diffusion (weighted cumulative, optionally multi‑t)
    # ----------------------------------------------------------------
    def _single_diffusion(t_cur):
        """Diffuse X_norm with the chosen diffusion scheme for a single t."""
        if t_cur <= 0:
            return X_norm.copy()

        if cumulative:
            # classic equal‑weight averaging
            return _cumulative_diffuse(X_norm, diff_op, t_cur)
        else:
            # weighted geometric averaging
            return _weighted_cumulative_diffuse(X_norm, diff_op, t_cur, weight_decay)

    if multi_t:
        # Build a list of diffusion times, enforce non‑negative and unique.
        t_vals = sorted({max(0, t + off) for off in t_offsets})
        if verbose:
            print("[magic_denoise] multi‑t ensembling over:", t_vals)
        diffused_list = [_single_diffusion(ti) for ti in t_vals]
        diffused = np.mean(diffused_list, axis=0)
    else:
        diffused = _single_diffusion(t)

    # ----------------------------------------------------------------
    # 8️⃣  Low‑rank (SVD) regularisation – blend with diffusion
    # ----------------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------------
    # 9️⃣  Blend with the raw normalised matrix (helps avoid oversmoothing)
    # ----------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print(f"[magic_denoise] blending diffused with raw (α={blend_alpha})")
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------------
    # 🔟  Inverse Anscombe transform and restore original library sizes
    # ----------------------------------------------------------------
    # At this point diffused lives in the sqrt‑space and is still row‑stochastic.
    data = np.square(diffused)                     # back to count‑scale (still scaled by sqrt‑libsize)
    data = data * libsize_sqrt                      # re‑introduce per‑cell library size

    # ----------------------------------------------------------------
    # 1️⃣1️⃣  Gene‑wise proportion scaling (keeps global gene distribution)
    # ----------------------------------------------------------------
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

    # ----------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of tiny values (helps Poisson loss)
    # ----------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] applying conditional shrinkage (β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------------
    # 1️⃣3️⃣  Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------------
    # 📤  Return dense ndarray (same shape as input)
    # ----------------------------------------------------------------
    return data
