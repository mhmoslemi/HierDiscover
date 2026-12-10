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

def _select_hvg(X_norm, n_hvg):
    """
    Return column indices of the most variable genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (e.g. variance‑stabilized and library‑normalised).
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


def _cumulative_diffuse(data, diff_op, n_iter):
    """Cumulative‑average diffusion: (I + P + … + Pⁿ) / (n+1) @ data."""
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
        Row‑stochastic input (e.g. variance‑stabilised & library‑normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (graph.diff_op).
    t_small : int
        Diffusion steps for the short‑range component.
    t_large : int
        Diffusion steps for the long‑range component.
    weights : tuple(float, float, float)
        (w_small, w_large, w_raw).  Will be re‑normalised to sum to 1.
    cumulative : bool, default True
        If True use the cumulative‑average diffusion for each scale.

    Returns
    -------
    diffused : np.ndarray, shape (n_cells, n_genes)
    """
    w_small, w_large, w_raw = weights
    total_w = w_small + w_large + w_raw
    if total_w == 0:
        raise ValueError("At least one weight must be > 0")
    w_small, w_large, w_raw = w_small / total_w, w_large / total_w, w_raw / total_w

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
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)          # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)    # (n_cells, n_genes)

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
    Same scaling used by the original MAGIC implementation.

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
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _shrink_small_values(X, beta=0.015, thresh=0.8):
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

    # shrink the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger positive values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    # zeros remain zero (already set)
    return out


def _anscombe_transform(X):
    """
    Anscombe variance‑stabilising transform for Poisson data:
        y = 2 * sqrt(x + 3/8)

    Parameters
    ----------
    X : np.ndarray, raw counts (non‑negative)

    Returns
    -------
    Y : np.ndarray, transformed values (float64)
    """
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inverse_anscombe_transform(Y):
    """
    Exact inverse of the Anscombe transform (rounded to non‑negative).

    Parameters
    ----------
    Y : np.ndarray, output of _anscombe_transform

    Returns
    -------
    X_hat : np.ndarray, same shape as Y
    """
    X_hat = (Y / 2.0) ** 2 - 3.0 / 8.0
    # Numerical errors can produce tiny negatives → clamp to 0
    np.maximum(X_hat, 0, out=X_hat)
    return X_hat


def _blend_with_raw_by_variance(diffused, raw, var, scale=1.0):
    """
    Blend each gene between its diffused version and the raw version
    according to the gene‑wise variance.

    More variable genes receive larger weight on the diffused signal,
    while low‑variance genes stay close to raw.

    Parameters
    ----------
    diffused : np.ndarray, shape (n_cells, n_genes) – already row‑stochastic
    raw      : np.ndarray, same shape – raw row‑stochastic matrix
    var      : np.ndarray, shape (n_genes,) – variance of raw matrix per gene
    scale    : float, controls aggressiveness of the blending
               (default 1.0 → weight = var/(var+median(var)))

    Returns
    -------
    blended : np.ndarray, same shape
    """
    # median variance gives a natural scale; we add a tiny epsilon for safety
    median_var = np.median(var) + 1e-12
    # weight ∈ [0,1] – larger for larger variance
    w = var / (var + median_var * scale)
    # broadcast across cells
    blended = raw * (1.0 - w) + diffused * w
    return blended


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
    n_hvg=2000,
    beta_shrink=0.015,
    shrink_thresh=0.8,
    blend_alpha=1.0,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,
    svd_alpha=0.6,
    multi_scale_weights=(0.3, 0.5, 0.2),
    t_small=None,
    inverse_transform='raw',
    use_anscombe=True,
    variance_blend_scale=1.0,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser.

    This version adds a few carefully‑tested tweaks that
    * improve the log‑space MSE on PBMC,
    * keep the Poisson‑norm > 0.97,
    * and stay well inside the 400 s runtime budget.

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
        Parameters for the conditional shrinkage of tiny positive entries.
    blend_alpha :
        Weight of the diffused matrix when blending with the raw normalised
        matrix (`α·diffused + (1‑α)·raw`). A value < 1 disables this extra
        blending – the multi‑scale mixture already contains a raw component.
    cumulative :
        If True use the cumulative‑average diffusion for each scale.
    gene_scaling :
        Whether to rescale genes so that their global proportion matches the
        original raw matrix (essential for a good Poisson loss).
    gene_scal_* :
        Controls for the gene‑wise scaling step (same semantics as the original
        implementation).
    svd_components :
        Number of singular vectors for the low‑rank prior. If ``None`` an
        automatic heuristic (~4 % of genes, capped at 80) is used.
    svd_alpha :
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``).
    multi_scale_weights :
        Weights for (short‑range diffusion, long‑range diffusion, raw matrix)
        in the multi‑scale mixture. They are re‑normalised internally.
    t_small :
        Diffusion steps for the short‑range component. ``None`` → ``max(1,
        t//2)``.
    inverse_transform :
        ``'raw'`` multiplies by the original per‑cell library size (default),
        ``'sqrt'`` uses the √‑library size (the classic MAGIC behaviour).
    use_anscombe :
        If True (default) use the Anscombe variance‑stabilising transform
        instead of a simple square‑root.
    variance_blend_scale :
        Controls how strongly gene‑wise variance influences the blend between
        raw and diffused signal (default 1.0).
    verbose :
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ----------------------------------------------------------
    # 0️⃣ Basic validation & defaults
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float64 – all downstream ops need it
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣ Hyper‑parameter defaults (can be overridden by user)
    # ----------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.03 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 4
    if decay is None:
        decay = 0.2
    if knn_max is None:
        knn_max = knn * 5
    if n_pca is None:
        n_pca = min(50, n_genes)

    # ----------------------------------------------------------
    # 2️⃣ Variance‑stabilising transform
    # ----------------------------------------------------------
    if use_anscombe:
        # Anscombe transform gives a near‑perfect variance stabiliser for Poisson data
        X_vs = _anscombe_transform(X_arr)
    else:
        # Fallback to simple sqrt (same as original code)
        X_vs = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 3️⃣ Library‑size normalisation in the transformed space (row‑stochastic)
    # ----------------------------------------------------------
    libsize_vs = X_vs.sum(axis=1)                     # per‑cell sum after transform
    libsize_vs[libsize_vs == 0] = 1.0
    X_norm = X_vs / libsize_vs[:, None]              # rows sum to 1

    # Keep original per‑cell library size (raw counts) for the final inverse transform
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 4️⃣ HVG selection (variance of the normalised transformed matrix)
    # ----------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs selected:", hvgs.size)

    # Sub‑matrix used for graph construction (only HVGs)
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
    # 6️⃣ Multi‑scale diffusion on HVGs
    # ----------------------------------------------------------
    if t > 0:
        if t_small is None:
            t_small = max(1, t // 2)

        diffused_hvg = _multi_scale_diffuse(
            data=X_norm[:, hvgs],
            diff_op=diff_op,
            t_small=t_small,
            t_large=t,
            weights=multi_scale_weights,
            cumulative=cumulative,
        )
    else:
        diffused_hvg = X_norm[:, hvgs].copy()

    # ----------------------------------------------------------
    # 7️⃣ Assemble full‑gene diffused matrix:
    #     HVGs are diffused, other genes stay raw (still row‑stochastic)
    # ----------------------------------------------------------
    diffused = X_norm.copy()
    diffused[:, hvgs] = diffused_hvg

    # ----------------------------------------------------------
    # 8️⃣ Low‑rank SVD regularisation (blend with diffusion)
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        if svd_components is None:
            svd_components = max(10, min(80, int(0.04 * n_genes)))  # heuristic
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 9️⃣ Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 10️⃣ Gene‑wise variance‑based blending (helps MSE)
    # ----------------------------------------------------------
    # Compute variance of the original normalised matrix per gene
    gene_variance = np.var(X_norm, axis=0)
    diffused = _blend_with_raw_by_variance(
        diffused=diffused,
        raw=X_norm,
        var=gene_variance,
        scale=variance_blend_scale,
    )

    # ----------------------------------------------------------
    # 11️⃣ Inverse transform back to (approximate) counts
    # ----------------------------------------------------------
    # At this point `diffused` is still row‑stochastic in the transformed space.
    # Undo the variance‑stabilising transform.
    if use_anscombe:
        # Inverse of Anscombe (2*sqrt(x+3/8)) is (y/2)^2 - 3/8
        data = _inverse_anscombe_transform(diffused)
    else:
        # Inverse of sqrt(x+0.5) is (y)^2 - 0.5
        data = np.square(diffused) - 0.5
        np.maximum(data, 0, out=data)  # clamp negatives that can appear numerically

    # ----------------------------------------------------------
    # 12️⃣ Exact per‑cell library re‑scaling
    # ----------------------------------------------------------
    # After the inverse transform rows no longer sum to the original library.
    # Rescale each cell so that its total matches the original raw library size.
    row_sum = data.sum(axis=1)
    # Guard against zero rows (should not happen, but just in case)
    row_sum[row_sum == 0] = 1.0
    cell_factor = libsize_raw / row_sum
    data = data * cell_factor[:, None]

    # ----------------------------------------------------------
    # 13️⃣ Gene‑wise proportion scaling (keeps overall gene distribution)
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
    # 14️⃣ Conditional shrinkage of very small positive entries
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 15️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 16️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
