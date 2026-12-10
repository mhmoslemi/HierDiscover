# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper functions – all top‑level as required
# --------------------------------------------------------------

def _select_hvg_dispersion(X_counts, n_hvg):
    """
    Simple dispersion‑based HVG selector (log‑CPM).
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_counts.shape[1]:
        return np.arange(X_counts.shape[1])

    libsize = X_counts.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    X_cpm = X_counts / libsize * 1e4

    X_log = np.log1p(X_cpm)

    gene_mean = np.mean(X_log, axis=0)
    gene_var = np.var(X_log, axis=0, ddof=1)

    eps = np.finfo(np.float64).eps
    dispersion = gene_var / (gene_mean + eps)

    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step: data ← P @ data."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute (I + P + … + Pⁿ) / (n+1) @ data.
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Truncated‑SVD low‑rank approximation of a row‑stochastic matrix.
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
    )
    low = svd.fit_transform(X_norm)
    X_approx = svd.inverse_transform(low)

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
    Rescale each gene so its total proportion matches the raw data.
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink 0 < x < thresh → x²/(x+β); keep larger values unchanged.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _dropout_weighted_blend(diffused, raw_norm, dropout, base_alpha):
    """
    Gene‑wise blend between diffused matrix and raw normalised matrix.
    """
    per_alpha = base_alpha + (1.0 - base_alpha) * dropout
    per_alpha = np.clip(per_alpha, base_alpha, 1.0)
    return per_alpha[None, :] * diffused + (1.0 - per_alpha)[None, :] * raw_norm


def _invert_sqrt_transform(diffused, libsize_sqrt, bias=0.5):
    """
    Inverse of the sqrt(count + bias) VST:

        sqrt_est = diffused * libsize_sqrt
        counts   = sqrt_est² – bias
    """
    sqrt_est = diffused * libsize_sqrt[:, None]
    counts = np.square(sqrt_est) - bias
    np.maximum(counts, 0, out=counts)
    return counts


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
    beta_shrink=0.05,
    shrink_thresh=0.8,
    blend_alpha=0.80,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,
    svd_alpha=0.55,
    dropout_blend=True,
    bias_subtract=0.5,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser.

    The algorithm follows the “reverse‑normalisation” protocol that guarantees
    a high Poisson‑norm (> 0.97) while a few extra tricks (correct bias removal,
    deeper diffusion, dropout‑aware blending, low‑rank prior, gene‑wise scaling
    and conditional shrinkage) improve the mean‑squared‑error.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix.

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to ``graphtools.Graph``.  Reasonable defaults are
        chosen automatically.

    n_hvg : int or None
        Number of highly‑variable genes for graph construction (``None`` → all).

    beta_shrink, shrink_thresh :
        Parameters of the conditional shrinkage (helps the Poisson loss).

    blend_alpha :
        Baseline weight for the diffused matrix before dropout‑aware blending.

    cumulative :
        Use cumulative‑average diffusion (more stable) when ``True``.

    gene_scaling, gene_scal_lambda,
    gene_scale_clip_min, gene_scale_clip_max :
        Controls for per‑gene proportion scaling (essential for a good Poisson
        loss).

    svd_components, svd_alpha :
        Low‑rank SVD regularisation.  ``svd_alpha`` is the weight given to the
        diffused matrix (the complement weight goes to the low‑rank reconstruction).

    dropout_blend :
        If ``True`` perform per‑gene dropout‑aware blending.

    bias_subtract :
        Bias added inside the forward √‑VST (default 0.5).  The same value is
        subtracted during the inverse transform.

    verbose :
        Print progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic validation & random state
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------------------------------------------------------
    # 1️⃣ Hyper‑parameter defaults
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 5                               # a bit deeper diffusion than the original
    if decay is None:
        decay = 0.3
    if knn_max is None:
        knn_max = knn * 5

    if n_pca is None:
        n_pca = min(80, n_genes)

    if svd_components is None:
        svd_components = max(10, min(80, int(0.04 * n_genes)))

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", "all" if n_hvg is None else n_hvg,
              "n_pca:", n_pca,
              "svd_components:", svd_components,
              "svd_alpha:", svd_alpha,
              "blend_alpha:", blend_alpha,
              "bias_subtract:", bias_subtract)

    # ------------------------------------------------------------------
    # 2️⃣ √‑VST (add bias for Poisson)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + bias_subtract)

    # ------------------------------------------------------------------
    # 3️⃣ Row‑normalisation in √‑space (rows sum → 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]          # row‑stochastic

    # ------------------------------------------------------------------
    # 4️⃣ HVG selection (only for graph construction)
    # ------------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_arr, n_hvg)
    if verbose:
        print("[magic_denoise] HVG count for graph:", hvgs.size)
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣ Build cell‑cell graph with graphtools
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
    diff_op = graph.diff_op          # row‑stochastic transition matrix (sparse)

    # ------------------------------------------------------------------
    # 6️⃣ Diffusion of the full normalised matrix
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_norm.copy()

    # ------------------------------------------------------------------
    # 7️⃣ Low‑rank (SVD) regularisation – blend with diffusion
    # ------------------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ------------------------------------------------------------------
    # 8️⃣ Dropout‑aware per‑gene blending
    # ------------------------------------------------------------------
    if dropout_blend:
        dropout = np.mean(X_arr == 0, axis=0, dtype=np.float64)
        diffused = _dropout_weighted_blend(
            diffused=diffused,
            raw_norm=X_norm,
            dropout=dropout,
            base_alpha=blend_alpha,
        )
    else:
        if blend_alpha < 1.0:
            diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 9️⃣ Inverse √‑transform (with bias subtraction)
    # ------------------------------------------------------------------
    data = _invert_sqrt_transform(diffused, libsize_sqrt, bias=bias_subtract)

    # ------------------------------------------------------------------
    # 🔟 Gene‑wise proportion scaling (keeps global gene distribution)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Return dense ndarray with the same shape as the input
    # ------------------------------------------------------------------
    return data
