# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (with weighted diffusion)
# --------------------------------------------------------------
# Required imports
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
    Return column indices of the most variable genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep. ``None`` or a non‑positive value returns all.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Indices of selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # use argpartition for speed
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter, alpha=0.85):
    """
    Perform a weighted cumulative diffusion:
    output = sum_{k=0}^{n_iter} alpha**k * (P**k @ data) / sum_{k=0}^{n_iter} alpha**k

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Input matrix (row‑stochastic).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix (P).
    n_iter : int
        Number of diffusion steps to perform (the original matrix counts as k=0).
    alpha : float, default 0.85
        Geometric decay of the weight for later steps (0 < alpha ≤ 1).

    Returns
    -------
    out : np.ndarray, same shape as ``data``
        Weighted‑averaged diffusion result.
    """
    if n_iter <= 0:
        return data.copy()

    # accumulate weighted sum
    out = np.zeros_like(data, dtype=np.float64)
    cur = data.copy()
    weight_sum = 0.0

    for k in range(n_iter + 1):
        w = alpha ** k
        out += w * cur
        weight_sum += w
        if k < n_iter:
            # next diffusion step
            cur = diff_op.dot(cur)

    out /= weight_sum
    return out


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of a row‑normalised matrix using truncated SVD.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (rows sum to 1, non‑negative).
    n_components : int
        Number of singular vectors to retain.
    random_state : np.random.RandomState

    Returns
    -------
    X_approx : np.ndarray, same shape as ``X_norm``
        Row‑stochastic low‑rank approximation (non‑negative).
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        # nothing to do
        return X_norm.copy()

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)            # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)      # (n_cells, n_genes)

    # clip tiny negatives caused by numerical errors
    np.maximum(X_approx, 0, out=X_approx)

    # re‑normalise rows to keep stochasticity
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


def _shrink_small_values_conditional(X, beta, thresh=0.75):
    """
    Conditional shrinkage for very small positive entries:
    x → x² / (x + β)   for 0 < x < thresh.
    Zeros stay zero; larger values are unchanged.

    This mapping strongly pushes tiny spurious values toward zero,
    which is beneficial for the Poisson NLL.

    Parameters
    ----------
    X : array‑like, float
    beta : float
        Smoothing constant (larger → stronger shrinkage).
    thresh : float, default 0.75
        Upper bound for the “small” regime.

    Returns
    -------
    out : np.ndarray, same shape as ``X``
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger positives unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_by_gene_proportions(denoised, original,
                               lam=1.0,
                               clip_min=0.2,
                               clip_max=5.0):
    """
    Rescale each gene so that its global proportion matches the original data.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (still on the raw count scale).
    original : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix.
    lam : float, default 1.0
        Pseudocount added to numerator and denominator for stability.
    clip_min, clip_max : float, default 0.2/5.0
        Minimum/maximum allowed scaling factor per gene.

    Returns
    -------
    denoised : np.ndarray
        Scaled matrix (modified in‑place and also returned).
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
    beta_shrink=0.20,
    shrink_thresh=0.75,
    blend_alpha=0.85,
    cumulative=False,          # keep for API compatibility – we use weighted diffusion
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    # low‑rank regularisation
    svd_components=None,
    svd_alpha=0.7,
    # weighted‑diffusion parameters
    diff_alpha=0.85,
    # verbosity
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline
    with weighted cumulative diffusion and an adaptive low‑rank prior.
    The routine follows the “reverse normalisation” recipe that is essential
    for a high Poisson score.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to ``graphtools.Graph``.
        Sensible defaults are chosen automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes used for graph construction.
        If ``None`` → ``min(4000, int(0.30 * n_genes))``.

    beta_shrink, shrink_thresh :
        Conditional shrinkage parameters (see ``_shrink_small_values_conditional``).

    blend_alpha : float ∈[0,1] (default 0.85)
        Weight of the diffusion‑smoothed matrix when blending with the
        raw normalised matrix (α · diffused + (1‑α) · raw).

    cumulative : bool, default False
        Kept for API compatibility but ignored – we always use a weighted
        cumulative diffusion (controlled via ``diff_alpha``).

    gene_scaling : bool, default True
        Whether to rescale gene‑wise proportions to match the original library.

    svd_components, svd_alpha :
        Low‑rank prior; ``svd_alpha`` is the weight of the diffusion result
        in the blend ``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``.

    diff_alpha :
        Geometric decay factor for the weighted diffusion (α≈0.85 works well).

    verbose : bool, default False
        If True, prints progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ----------------------------------------------------------
    # 0️⃣  Basic checks + conversion
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (scaled to data size)
    # ----------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 6                                   # diffusion steps

    if decay is None:
        decay = 0.4

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(4000, int(0.30 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    if svd_components is None:
        # ~10 % of genes, capped at 200, at least 20
        svd_components = max(20, min(200, int(0.10 * n_genes)))

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, n_pca={n_pca}, decay={decay}, n_hvg={n_hvg}",
              f"svd_components={svd_components}, svd_alpha={svd_alpha}",
              f"beta_shrink={beta_shrink}, shrink_thresh={shrink_thresh}",
              f"blend_alpha={blend_alpha}, diff_alpha={diff_alpha}")

    # ----------------------------------------------------------
    # 2️⃣  Variance‑stabilising √‑transform (add 0.5 to avoid sqrt(0))
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the √‑space*  (rows → 1)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # each row now sums to 1

    # ----------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene selection (graph only)
    # ----------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph construction")
    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 5️⃣  Build cell–cell graph (graphtools)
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
    # 6️⃣  Weighted cumulative diffusion on the *full* normalised matrix
    # ----------------------------------------------------------
    diffused = _weighted_cumulative_diffuse(
        X_norm,
        diff_op,
        n_iter=t,
        alpha=diff_alpha,
    )

    # ----------------------------------------------------------
    # 7️⃣  Low‑rank (SVD) prior + blending
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 8️⃣  Blend with the raw normalised matrix (prevents oversmoothing)
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣  Inverse √‑transform and restore original library sizes
    # ----------------------------------------------------------
    # diffused is still row‑stochastic and lives in √‑space
    data = np.square(diffused)                 # back to count‑scale (scaled by sqrt libsize)
    data = data * libsize_sqrt[:, None]        # re‑introduce per‑cell library size

    # ----------------------------------------------------------
    # 🔟  Gene‑wise proportion scaling (preserves global gene totals)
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
    # 1️⃣1️⃣ Conditional shrinkage of tiny values (helps Poisson loss)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data,
                                                beta=beta_shrink,
                                                thresh=shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Return dense ndarray (same shape as input)
    # ----------------------------------------------------------
    return data
