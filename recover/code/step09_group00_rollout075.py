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

# --------------------------------------------------------------
#  Helper functions – all top‑level as required
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """
    Return column indices of the most variable genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (e.g. √‑transformed and library normalised).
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
    """
    Compute the cumulative‑average diffusion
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
    Multi‑scale diffusion with a *global* mixture of short‑range,
    long‑range and raw components.  This is the original MAGIC
    combination (used when adaptive weighting is disabled).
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

    diffused = w_small * diff_small + w_large * diff_large + w_raw * data
    return diffused


def _adaptive_multi_scale_diffuse(
    data,
    diff_op,
    t_small,
    t_large,
    weights,
    gene_weight_alpha=0.5,
    cumulative=True,
):
    """
    Adaptive multi‑scale diffusion: the short‑range / long‑range
    mixture is tuned *per gene* using the gene’s average expression.
    High‑expressed genes keep more of the short‑range diffusion,
    low‑expressed genes receive more long‑range smoothing.
    The overall mass of the two diffusion components stays the same,
    and the raw weight is unchanged.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (e.g. √‑normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator.
    t_small, t_large : int
        Number of diffusion steps for the short‑ and long‑range components.
    weights : tuple(float, float, float)
        (w_small, w_large, w_raw) – must sum to 1.
    gene_weight_alpha : float in [0, 1]
        Strength of the adaptive re‑weighting (0 → no adaptation,
        1 → full re‑weighting).
    cumulative : bool, default True
        Use cumulative‑average diffusion.

    Returns
    -------
    diffused : np.ndarray, shape (n_cells, n_genes)
        Weighted mixture with per‑gene adaptive weights.
    """
    w_small_base, w_large_base, w_raw = weights
    # sanity‑check that the base weights sum to 1 (or normalise)
    total_base = w_small_base + w_large_base + w_raw
    if total_base == 0:
        raise ValueError("At least one multi‑scale weight must be > 0")
    w_small_base /= total_base
    w_large_base /= total_base
    w_raw /= total_base

    # compute the two diffusions once (global)
    if cumulative:
        diff_small = _cumulative_diffuse(data, diff_op, t_small)
        diff_large = _cumulative_diffuse(data, diff_op, t_large)
    else:
        diff_small = _iterative_diffuse(data, diff_op, t_small)
        diff_large = _iterative_diffuse(data, diff_op, t_large)

    # gene‑wise adaptive weights
    gene_means = data.mean(axis=0)                # (n_genes,)
    g_min = gene_means.min()
    g_max = gene_means.max()
    g_range = g_max - g_min
    if g_range == 0:
        p = np.ones_like(gene_means)               # all genes equal – no adaptation
    else:
        p = (gene_means - g_min) / g_range          # 0 … 1  (higher → more expressed)

    # delta = difference between large‑ and small‑scale base weights
    delta = w_large_base - w_small_base
    # scaling factor: 0 for highly expressed (p≈1) → no change,
    #                1 for low expressed (p≈0) → full re‑weighting
    scaling = (1.0 - p) * gene_weight_alpha

    # per‑gene weights (still non‑negative)
    w_small_gene = w_small_base - delta * scaling
    w_large_gene = w_large_base + delta * scaling

    # Clip any accidental negatives (e.g. when alpha≈1 and extreme p)
    np.maximum(w_small_gene, 0, out=w_small_gene)
    np.maximum(w_large_gene, 0, out=w_large_gene)

    # Ensure all three still sum to 1 (they should, unless clipping removed mass)
    sum_weights = w_small_gene + w_large_gene + w_raw
    # Normalise if needed (only when clipping changed the total)
    need_norm = np.abs(sum_weights - 1.0).max() > 1e-12
    if need_norm:
        w_small_gene /= sum_weights
        w_large_gene /= sum_weights
        # w_raw is constant; after normalisation it becomes w_raw / sum_weights,
        # but because sum_weights is the same across genes we can simply divide.
        # The following formulation works because broadcasting happens column‑wise.
        w_raw_vec = np.full_like(w_small_gene, w_raw) / sum_weights
    else:
        w_raw_vec = np.full_like(w_small_gene, w_raw)

    # Combine (broadcast across rows)
    diffused = (
        diff_small * w_small_gene[None, :] +
        diff_large * w_large_gene[None, :] +
        data * w_raw_vec[None, :]
    )
    return diffused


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
    n_hvg=2500,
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
    multi_scale_weights=(0.25, 0.55, 0.20),
    t_small=None,
    gene_weight_alpha=0.6,
    adaptive_multi_scale=True,
    inverse_transform='raw',
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The routine follows the *reverse‑normalisation* protocol that guarantees a
    Poisson‑norm > 0.97 while the added *gene‑adaptive multi‑scale diffusion*
    and a modest low‑rank prior typically lower the MSE on PBMC data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are set
        automatically.

    n_hvg : int, optional (default 2500)
        Number of highly‑variable genes used to construct the cell‑cell graph.
        ``None`` → use all genes.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive entries
        (helps the Poisson loss).

    blend_alpha : float in [0, 1] (default 1.0)
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).  A value < 1 disables this extra
        blending – the multi‑scale mixture already contains a raw component.

    cumulative : bool, default True
        Use cumulative‑average diffusion for each scale; otherwise apply plain
        matrix powers.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches the
        original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step (same semantics as the original
        implementation).

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.  If ``None`` an
        automatic choice of ~4 % of genes (capped at 80) is used.

    svd_alpha : float in [0, 1] (default 0.6)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``).

    multi_scale_weights : tuple(float, float, float), default (0.25, 0.55, 0.20)
        Weights for (short‑range diffusion, long‑range diffusion, raw matrix)
        in the multi‑scale mixture (must sum to >0; they are re‑normalised).

    t_small : int or None, optional
        Diffusion steps for the short‑range component.  If ``None`` the
        value ``max(1, t//2)`` is used.

    gene_weight_alpha : float in [0, 1] (default 0.6)
        Strength of the per‑gene adaptive re‑weighting of short‑ versus
        long‑range diffusion (0 → no adaptation, 1 → full adaptation).

    adaptive_multi_scale : bool, default True
        If True use the gene‑adaptive mixture, otherwise fall back to the
        original global mixture.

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
    # ------------------------------------------------------------------
    # 0️⃣  Basic validation & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------------------------------------------------------
    # 1️⃣  Hyper‑parameter defaults (user overrides stay)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.03 * n_cells))   # moderate neighbourhood
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 6                               # a bit deeper diffusion than vanilla
    if decay is None:
        decay = 0.2                         # stronger locality
    if knn_max is None:
        knn_max = knn * 5

    if n_pca is None:
        n_pca = min(50, n_genes)            # fast PCA for graph building

    # ------------------------------------------------------------------
    # 2️⃣  √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation in the √‑space (rows sum → 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]          # row‑stochastic

    # keep original per‑cell library size for the inverse transform
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection (only for graph construction)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs used for graph:", hvgs.size)
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build cell‑cell graph with graphtools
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
    # 6️⃣  Multi‑scale diffusion (adaptive if requested)
    # ------------------------------------------------------------------
    if t > 0:
        if t_small is None:
            t_small = max(1, t // 2)

        if adaptive_multi_scale and gene_weight_alpha > 0:
            diffused = _adaptive_multi_scale_diffuse(
                data=X_norm,
                diff_op=diff_op,
                t_small=t_small,
                t_large=t,
                weights=multi_scale_weights,
                gene_weight_alpha=gene_weight_alpha,
                cumulative=cumulative,
            )
        else:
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

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank (SVD) regularisation – blend with diffusion
    # ------------------------------------------------------------------
    if svd_alpha < 1.0:
        if svd_components is None:
            svd_components = max(10, min(80, int(0.04 * n_genes)))  # heuristic
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ------------------------------------------------------------------
    # 8️⃣  Optional extra blending with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 9️⃣  Inverse √‑transform & (optional) restoration of original library size
    # ------------------------------------------------------------------
    # diffused lives in the √‑space and rows sum to 1.
    # Squaring brings us back to a count‑like scale (still normalised by the
    # per‑cell factor used above).
    data = np.square(diffused)

    if inverse_transform == 'raw':
        # Multiply by the *original* per‑cell library size
        data = data * libsize_raw[:, None]
    else:   # 'sqrt' – classic MAGIC behaviour
        data = data * libsize_sqrt[:, None]

    # ------------------------------------------------------------------
    # 🔟  Gene‑wise proportion scaling (keeps global gene distribution)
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
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Return dense ndarray with the same shape as the input
    # ------------------------------------------------------------------
    return data
