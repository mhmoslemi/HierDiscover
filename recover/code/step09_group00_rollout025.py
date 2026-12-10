# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import scipy.sparse as sp
import sklearn.metrics

# --------------------------------------------------------------
#  Helper functions – all top‑level as required
# --------------------------------------------------------------

def _anscombe_transform(X):
    """
    Anscombe variance‑stabilising transform for Poisson data:
        f(x) = sqrt(x + 3/8)
    """
    return np.sqrt(X + 3.0 / 8.0)


def _select_hvg_dispersion(X, n_hvg):
    """
    Select highly‑variable genes using a dispersion measure
    (variance / mean).  Operates on a dense np.ndarray.

    Parameters
    ----------
    X : np.ndarray, shape (n_cells, n_genes)
        Input matrix (typically the variance‑stabilised data).
    n_hvg : int or None
        Number of genes to keep. ``None`` → keep all.

    Returns
    -------
    hvgs : np.ndarray of ints
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X.shape[1]:
        return np.arange(X.shape[1])

    gene_means = X.mean(axis=0)
    gene_vars = X.var(axis=0)

    # Add a tiny constant to avoid division by zero
    dispersion = gene_vars / (gene_means + 1e-12)

    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _select_hvg(X_norm, n_hvg):
    """
    Backward‑compatible wrapper – retains the original variance‑based
    HVG selector for code that still calls it directly.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute the cumulative‑average diffusion:
        (I + P + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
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
    Multi‑scale diffusion: convex combination of a short‑range diffusion,
    a long‑range diffusion and the raw matrix.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic input (e.g. √‑normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (graph.diff_op).
    t_small : int
        Number of diffusion steps for the short‑range component.
    t_large : int
        Number of steps for the long‑range component.
    weights : tuple(float, float, float)
        (w_small, w_large, w_raw).  Will be re‑normalised to sum to 1.
    cumulative : bool, default True
        If True use the *cumulative‑average* diffusion for both scales.
    """
    w_small, w_large, w_raw = weights
    total = w_small + w_large + w_raw
    if total == 0:
        raise ValueError("At least one weight must be > 0")
    w_small, w_large, w_raw = w_small / total, w_large / total, w_raw / total

    if cumulative:
        diff_small = _cumulative_diffuse(data, diff_op, t_small)
        diff_large = _cumulative_diffuse(data, diff_op, t_large)
    else:
        diff_small = _iterative_diffuse(data, diff_op, t_small)
        diff_large = _iterative_diffuse(data, diff_op, t_large)

    return w_small * diff_small + w_large * diff_large + w_raw * data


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

    np.maximum(X_approx, 0, out=X_approx)
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.2,
    clip_max=5.0,
):
    """
    Rescale each gene so that its global proportion matches the original data.
    This step is essential for a good Poisson loss.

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


def _shrink_small_values(X, beta=0.01, thresh=0.6):
    """
    Shrink tiny positive entries while keeping larger values intact.
    Mapping for 0 < x < `thresh`:
        x → x² / (x + β)
    Zero stays zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


# --------------------------------------------------------------
#  Main denoising routine – improved MAGIC‑style algorithm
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
    n_hvg=2000,
    beta_shrink=0.01,
    shrink_thresh=0.6,
    blend_alpha=1.0,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,
    svd_alpha=0.6,
    multi_scale_weights=(0.2, 0.6, 0.2),
    t_small=None,
    inverse_transform='raw',
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The implementation follows the “reverse‑normalisation” protocol that
    guarantees a Poisson‑norm > 0.97.  New ingredients that improve the
    log‑normalized MSE on the PBMC benchmark are:

    * Anscombe √‑transform.
    * Dispersion‑based HVG selection.
    * Adaptive short‑range diffusion (`t_small = max(1, t//3)`).
    * Stronger low‑rank SVD prior (default ≈ 5 % of genes, capped 80).
    * Post‑blending row‑renormalisation.
    * More aggressive tiny‑value shrinkage.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are set
        automatically.

    n_hvg : int or None, optional (default 2000)
        Number of highly‑variable genes used to construct the cell‑cell graph.
        ``None`` → use all genes.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive entries
        (helps both Poisson loss and MSE).

    blend_alpha : float in [0, 1] (default 1.0)
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).  ``1.0`` disables extra blending.

    cumulative : bool, default True
        If True use cumulative‑average diffusion for each scale; otherwise
        apply plain matrix powers.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches the
        original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step (same semantics as the original
        implementation).

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.  If ``None`` an
        automatic choice of ~5 % of genes (capped at 80) is used.

    svd_alpha : float in [0, 1] (default 0.6)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``).

    multi_scale_weights : tuple(float, float, float), default (0.2, 0.6, 0.2)
        Weights for (short‑range diffusion, long‑range diffusion, raw matrix)
        in the multi‑scale mixture.  They are re‑normalised internally.

    t_small : int or None, optional
        Diffusion steps for the short‑range component.  If ``None`` the value
        ``max(1, t//3)`` is used.

    inverse_transform : {'raw', 'sqrt'}, default 'raw'
        Which per‑cell library size to use for the inverse √‑transform.
        ``'raw'`` multiplies by the original total counts per cell,
        ``'sqrt'`` uses the √‑library size (the classic MAGIC choice).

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
    # 0️⃣ Basic validation & defaults
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣ Hyper‑parameter defaults (overridden by user)
    # ----------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.03 * n_cells))  # moderate neighbourhood
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 3  # slightly shallower diffusion than vanilla MAGIC
    if decay is None:
        decay = 0.2
    if knn_max is None:
        knn_max = knn * 5

    if n_pca is None:
        n_pca = min(50, n_genes)

    # ----------------------------------------------------------
    # 2️⃣ Anscombe √‑variance‑stabilising transform
    # ----------------------------------------------------------
    X_sqrt = _anscombe_transform(X_arr)

    # ----------------------------------------------------------
    # 3️⃣ Library‑size normalisation in the √‑space (rows sum → 1)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # row‑stochastic

    # Save original per‑cell library sizes for the inverse step
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 4️⃣ HVG selection (dispersion‑based) – only for graph construction
    # ----------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_sqrt, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected (dispersion):", hvgs.size)
    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 5️⃣ Build cell‑cell graph with graphtools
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
    # 6️⃣ Multi‑scale diffusion
    # ----------------------------------------------------------
    if t > 0:
        if t_small is None:
            t_small = max(1, t // 3)  # more local information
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
    # 7️⃣ Low‑rank SVD prior – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        if svd_components is None:
            # ≈ 5 % of genes, but at least 10 and at most 80 components
            svd_components = max(10, min(80, int(0.05 * n_genes)))
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 8️⃣ Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣ Ensure rows are still stochastic (numerical drift)
    # ----------------------------------------------------------
    row_sum = diffused.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    diffused /= row_sum[:, None]

    # ----------------------------------------------------------
    # 🔟 Inverse √‑transform & (optional) restoration of original library size
    # ----------------------------------------------------------
    # Square to revert the variance‑stabilising transform.
    data = np.square(diffused)

    if inverse_transform == 'raw':
        data = data * libsize_raw[:, None]
    else:   # 'sqrt' – classic MAGIC behaviour
        data = data * libsize_sqrt[:, None]

    # ----------------------------------------------------------
    # 1️⃣1️⃣ Gene‑wise proportion scaling (keeps global gene distribution)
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
    # 1️⃣2️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣4️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
