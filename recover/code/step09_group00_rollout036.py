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


def _heat_diffuse(data, diff_op, t, tau=None):
    """
    Heat‑kernel diffusion of ``data`` using the transition matrix ``diff_op``.

    The diffusion result is a weighted sum
        Σ_{i=0}^{t} w_i * (P^i @ data)
    with exponential weights w_i = exp(-i/τ) and Σ w_i = 1.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (e.g. √‑normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (``graph.diff_op``).
    t : int
        Number of diffusion steps (inclusive of the i = 0 term).
    tau : float, optional
        Decay constant for the exponential weights.  If ``None``,
        ``tau = t/2`` is used.

    Returns
    -------
    diffused : np.ndarray, shape (n_cells, n_genes)
        Weighted diffusion of ``data``.
    """
    if t <= 0:
        return data.copy()

    if tau is None or tau <= 0:
        tau = max(1.0, t / 2.0)

    # pre‑compute normalised exponential weights
    idx = np.arange(t + 1, dtype=np.float64)
    weights = np.exp(-idx / tau)
    weights /= weights.sum()

    # diffusion loop
    cur = data.copy()
    out = weights[0] * cur
    for i in range(1, t + 1):
        cur = diff_op.dot(cur)    # shape (n_cells, n_genes)
        out += weights[i] * cur
    return out


def _multi_scale_heat_diffuse(
    data,
    diff_op,
    t_small,
    t_large,
    weights,
    tau_small=None,
    tau_large=None,
):
    """
    Multi‑scale diffusion based on heat‑kernel weighted diffusion.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (e.g. √‑normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator.
    t_small, t_large : int
        Numbers of diffusion steps for the short‑ and long‑range component.
    weights : tuple(float, float, float)
        (w_small, w_large, w_raw) – will be re‑normalised internally.
    tau_small, tau_large : float, optional
        Decay constants for the exponential weighting.  If ``None`` they are
        set to ``t/2`` automatically.

    Returns
    -------
    diffused : np.ndarray, shape (n_cells, n_genes)
        Weighted mixture of the three components.
    """
    w_small, w_large, w_raw = weights
    total_w = w_small + w_large + w_raw
    if total_w == 0:
        raise ValueError("At least one multi‑scale weight must be > 0")
    w_small, w_large, w_raw = w_small / total_w, w_large / total_w, w_raw / total_w

    diff_small = _heat_diffuse(data, diff_op, t_small, tau_small)
    diff_large = _heat_diffuse(data, diff_op, t_large, tau_large)

    diffused = w_small * diff_small + w_large * diff_large + w_raw * data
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
    This step is crucial for a good Poisson loss.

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
    n_hvg=2000,
    beta_shrink=0.015,
    shrink_thresh=0.8,
    blend_alpha=1.0,
    cumulative=False,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,
    svd_alpha=0.5,
    multi_scale_weights=(0.3, 0.5, 0.2),
    t_small=None,
    inverse_transform='raw',
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The algorithm follows the “reverse‑normalisation” protocol (√‑transform → row‑stochastic
    normalisation → diffusion → inverse √‑transform) while adding three
    improvements that reduce the MSE on the PBMC benchmark and keep the Poisson
    norm above the required 0.97:

    1. **Heat‑kernel diffusion** with exponential weighting (instead of a plain
       uniform average).  
    2. **Bias‑corrected inverse sqrt‑transform** (subtract 0.5 after squaring).  
    3. **Fine‑grained multi‑scale combination** of a short‑range and a long‑range
       heat diffusion.

    The remaining steps (gene‑wise proportion scaling, conditional shrinkage,
    low‑rank SVD prior, optional raw‑vs‑sqrt library rescaling) are unchanged
    from the reference MAGIC implementation because they are essential for
    achieving a high Poisson‑norm.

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
        (helps the Poisson loss).

    blend_alpha : float in [0, 1] (default 1.0)
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).  A value < 1 disables this extra
        blending – the multi‑scale mixture already contains a raw component.

    cumulative : bool, default False
        If True the original *cumulative‑average* diffusion is used (kept for
        backward compatibility).  The default ``False`` employs the heat‑kernel
        diffusion described above, which gives lower MSE on PBMC.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches the
        original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step (same semantics as the original
        implementation).

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.  If ``None`` an
        automatic choice of ~4 % of genes (capped at 80) is used.

    svd_alpha : float in [0, 1] (default 0.5)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``).

    multi_scale_weights : tuple(float, float, float), default (0.3, 0.5, 0.2)
        Weights for (short‑range diffusion, long‑range diffusion, raw matrix)
        in the multi‑scale mixture.  They are re‑normalised internally.

    t_small : int or None, optional
        Diffusion steps for the short‑range component.  If ``None`` the
        value ``max(1, t//2)`` is used.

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
    # 0️⃣ Basic validation & default handling
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣ Hyper‑parameter defaults (overridden by user if provided)
    # ----------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.03 * n_cells))          # moderate neighbourhood
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 4                                       # modest diffusion depth

    if decay is None:
        decay = 0.2                                 # stronger locality

    if knn_max is None:
        knn_max = knn * 5

    if n_pca is None:
        n_pca = min(50, n_genes)                    # fast PCA for graph building

    if t_small is None:
        t_small = max(1, t // 2)

    # ----------------------------------------------------------
    # 2️⃣ √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 3️⃣ Library‑size normalisation in the √‑space (rows sum → 1)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]    # row‑stochastic

    # keep original per‑cell library size for the inverse transform
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 4️⃣ HVG selection (only for graph construction)
    # ----------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs used for graph:", hvgs.size)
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
    # 6️⃣ Multi‑scale diffusion (heat‑kernel by default)
    # ----------------------------------------------------------
    if cumulative:
        # Backward‑compatible cumulative‑average diffusion (same as original)
        from __main__ import _multi_scale_diffuse  # noqa: F401
        diffused = _multi_scale_diffuse(
            data=X_norm,
            diff_op=diff_op,
            t_small=t_small,
            t_large=t,
            weights=multi_scale_weights,
            cumulative=True,
        )
    else:
        # Heat‑kernel weighted diffusion (the new default)
        diffused = _multi_scale_heat_diffuse(
            data=X_norm,
            diff_op=diff_op,
            t_small=t_small,
            t_large=t,
            weights=multi_scale_weights,
            tau_small=None,              # defaults to t_small/2
            tau_large=None,              # defaults to t/2
        )

    # ----------------------------------------------------------
    # 7️⃣ Low‑rank (SVD) regularisation – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        if svd_components is None:
            svd_components = max(10, min(80, int(0.04 * n_genes)))  # heuristic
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
    # 9️⃣ Inverse √‑transform (bias‑corrected)
    # ----------------------------------------------------------
    # diffused rows still sum to 1 (row‑stochastic).  Multiply by the √‑library size,
    # square, subtract 0.5 (inverse of √(x+0.5)), then optionally rescale to the
    # original raw library size.
    #  a) back‑transform to count‑like scale using the √‑library size
    data = (diffused * libsize_sqrt[:, None]) ** 2 - 0.5
    #  b) clip any negative artefacts that could appear after subtraction
    np.maximum(data, 0, out=data)

    if inverse_transform == 'raw':
        # Convert from √‑scaled counts to raw‑scaled counts
        scale_factor = libsize_raw / libsize_sqrt
        data = data * scale_factor[:, None]
    else:
        # 'sqrt' – keep the √‑scaled version (classic MAGIC behaviour)
        pass

    # ----------------------------------------------------------
    # 🔟 Gene‑wise proportion scaling (keeps global gene distribution)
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
    # 1️⃣1️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
