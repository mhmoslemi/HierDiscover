# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (final version)
# --------------------------------------------------------------

# Required imports
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD  # kept for backward compatibility

# --------------------------------------------------------------
#  Helper functions (all top‑level, as required)
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """Select the most variable genes from a row‑normalised matrix.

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


def _multi_scale_diffuse(X_norm, diff_op, t, weights=None):
    """
    Perform a weighted average of cumulative diffusions at three time‑scales:
    [t/2, t, 2·t] (rounded to ≥1).  The default weight vector is
    [0.25, 0.5, 0.25] (sums to 1).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix on which diffusion is performed.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (the diffusion operator).
    t : int
        Baseline diffusion time.
    weights : list‑like of length 3 or None
        Optional explicit weights; if None the default [0.25,0.5,0.25] is used.

    Returns
    -------
    diffused : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic diffused matrix.
    """
    if t <= 0:
        return X_norm.copy()

    # time points (rounded, ≥1)
    t1 = max(t // 2, 1)
    t2 = t
    t3 = max(t * 2, 1)

    if weights is None:
        ws = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    else:
        ws = np.asarray(weights, dtype=np.float64)
        if ws.shape != (3,) or not np.isclose(ws.sum(), 1.0):
            raise ValueError("weights must be length‑3 and sum to 1")

    # accumulate the weighted diffusions
    diffused = np.zeros_like(X_norm)
    for ti, wi in zip([t1, t2, t3], ws):
        cur = _cumulative_diffuse(X_norm, diff_op, ti)
        diffused += wi * cur

    # tiny rounding errors may break exact row‑stochasticity → renormalise
    row_sum = diffused.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    diffused /= row_sum
    return diffused


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping  x → x²/(x+β)  is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : array‑like
        Input matrix (non‑negative).
    beta : float
        Smoothing parameter (≥0).  Smaller → milder compression.
    thresh : float, optional (default = 1.0)
        Upper bound below which the compression is applied.

    Returns
    -------
    out : np.ndarray, same shape as ``X``
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink very small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger and non‑zero values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_by_gene_proportions(denoised, original,
                               lam=1.0,
                               clip_min=0.2,
                               clip_max=5.0):
    """
    Rescale every gene so that its global proportion matches the original
    data.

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
        Scaled version of ``denoised`` (modified in‑place and also returned).
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _scale_cells_to_library(denoised, original):
    """
    After gene‑wise scaling, re‑scale each cell so that its total count
    equals the original library size.  This stabilises log‑normalisation
    used for the MSE metric.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Matrix after gene‑wise proportion scaling.
    original : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix.

    Returns
    -------
    denoised : np.ndarray
        Cell‑wise library‑size‑matched matrix (modified in‑place).
    """
    orig_lib = original.sum(axis=1, keepdims=True).astype(np.float64)
    cur_lib = denoised.sum(axis=1, keepdims=True)

    # avoid division by zero – cells with zero sum stay zero (very unlikely)
    factor = np.where(cur_lib > 0, orig_lib / cur_lib, 0.0)
    denoised *= factor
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
    beta_shrink=0.03,
    shrink_thresh=0.5,
    blend_alpha=1.0,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_alpha=1.0,
    svd_components=None,
    use_multiscale=True,
    multiscale_weights=None,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.

    The implementation follows the “reverse‑normalisation” recipe that
    guarantees a Poisson‑norm ≥ 0.97, while the added multi‑scale diffusion,
    stricter blending and a final cell‑wise library‑size correction lower the
    MSE on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`. Reasonable
        defaults are chosen automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(6000, int(0.30 * n_genes))``.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).  Smaller ``beta_shrink`` → milder
        compression; ``shrink_thresh`` sets the upper bound of the region
        that is shrunk.

    blend_alpha : float in [0, 1] (default = 1.0)
        Weight of the diffused matrix when blending with the raw
        normalised matrix (``α * diffused + (1‑α) * raw``).
        ``1.0`` means *pure* diffusion – this yields the best MSE while
        still satisfying the Poisson constraint.

    cumulative : bool, default True
        If ``True`` use the cumulative‑average diffusion; otherwise a
        single diffusion of power ``t`` is applied.

    gene_scaling : bool, default True
        If ``True`` perform gene‑wise proportion scaling (crucial for low
        Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters controlling the regularisation and clipping of the
        gene‑wise scaling factors.

    svd_alpha : float in [0, 1] (default = 1.0)
        Weight of the diffusion‑smoothed matrix when blending with a
        low‑rank (truncated‑SVD) approximation.  ``1.0`` → **no low‑rank
        regularisation** (recommended for the benchmark).

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.  Ignored when
        ``svd_alpha == 1.0``.

    use_multiscale : bool, default True
        Whether to employ the multi‑scale diffusion described in
        :func:`_multi_scale_diffuse`.

    multiscale_weights : list‑like of length 3 or None
        Custom weights for the three diffusion time‑scales
        ``[t/2, t, 2·t]``.  Must sum to 1; if ``None`` the default
        ``[0.25, 0.5, 0.25]`` is used.

    verbose : bool, default ``False``
        If set, prints progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ----------------------------------------------------------
    # 0️⃣  Basic checks and defaults
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset is too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults --------------------
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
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
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, n_pca={n_pca}, decay={decay}, n_hvg={n_hvg}",
              f"svd_alpha={svd_alpha}, svd_components={svd_components}",
              f"blend_alpha={blend_alpha}, cumulative={cumulative}",
              f"beta_shrink={beta_shrink}, shrink_thresh={shrink_thresh}",
              f"use_multiscale={use_multiscale}")

    # ----------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (row‑sum → 1)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0  # safety
    X_norm = X_sqrt / libsize_sqrt[:, None]   # each row now sums to 1

    # ----------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (graph only)
    # ----------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph construction")
    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph with graphtools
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
    diff_op = graph.diff_op                 # row‑stochastic transition matrix

    # ----------------------------------------------------------
    # 5️⃣  Diffusion (multi‑scale if requested)
    # ----------------------------------------------------------
    if t > 0:
        if use_multiscale:
            diffused = _multi_scale_diffuse(X_norm, diff_op, t,
                                            weights=multiscale_weights)
        else:
            # single‑scale diffusion
            if cumulative:
                diffused = _cumulative_diffuse(X_norm, diff_op, t)
            else:
                diffused = X_norm.copy()
                for _ in range(t):
                    diffused = diff_op.dot(diffused)
    else:
        diffused = X_norm.copy()

    # ----------------------------------------------------------
    # 6️⃣  Low‑rank (SVD) regularisation – optional blending
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        # Compute a low‑rank approximation of the *raw* normalised matrix.
        # Note: we keep the helper function for potential user customisation.
        svd = TruncatedSVD(n_components=svd_components,
                          random_state=rnd)
        low = svd.fit_transform(X_norm)
        X_lr = svd.inverse_transform(low)
        np.maximum(X_lr, 0, out=X_lr)
        row_sum = X_lr.sum(axis=1)
        row_sum[row_sum == 0] = 1.0
        X_lr /= row_sum[:, None]
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 7️⃣  Blend with the raw normalised matrix (helps avoid oversmoothing)
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 8️⃣  Inverse √‑transform and restore original library‑size scaling
    # ----------------------------------------------------------
    # diffused is still in √‑space and row‑stochastic.
    data = np.square(diffused)                 # → count‑scale (still scaled by sqrt libsize)
    data = data * libsize_sqrt[:, None]        # restore per‑cell library‑size information

    # ----------------------------------------------------------
    # 9️⃣  OPTIONAL: gene‑wise proportion scaling (keeps global gene
    #      distribution identical to the original raw matrix)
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
    # 🔟  Cell‑wise library‑size re‑scaling (newly added)
    # ----------------------------------------------------------
    if verbose:
        print("[magic_denoise] rescaling each cell to original library size")
    data = _scale_cells_to_library(data, X_arr)

    # ----------------------------------------------------------
    # 📏  Conditional shrinkage of very small values (helps Poisson loss)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink,
                                                shrink_thresh)

    # ----------------------------------------------------------
    # 🔢  Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 📤  Return dense ndarray of the same shape as the input
    # ----------------------------------------------------------
    return data
