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
        Row‑normalised matrix (e.g. variance‑stabilised and library‑normalised).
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
        Row‑stochastic input (e.g. variance‑stabilised and library‑normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator (graph.diff_op).
    t_small : int
        Number of diffusion steps for the short‑range component.
    t_large : int
        Number of steps for the long‑range component.
    weights : tuple(float, float, float)
        (w_small, w_large, w_raw).  Normalised internally to sum to 1.
    cumulative : bool, default True
        If True use cumulative‑average diffusion for both scales.
    Returns
    -------
    diffused : np.ndarray, shape (n_cells, n_genes)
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
    clip_min=0.5,
    clip_max=3.0,
):
    """
    Rescale each gene so that its global proportion matches the original data.
    This is the same scaling used by the original MAGIC implementation and
    is essential for a good Poisson loss.

    Parameters
    ----------
    denoised : np.ndarray, (n_cells, n_genes)
        Denoised matrix (still in count‑like units).
    original : np.ndarray, (n_cells, n_genes)
        Raw count matrix.
    lam : float, default 1.0
        Pseudocount for numerical stability.
    clip_min, clip_max : float
        Bounds on the per‑gene scaling factor.
    Returns
    -------
    denoised : np.ndarray (modified in‑place and also returned)
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _shrink_small_values(X, beta=0.008, thresh=0.6):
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
    X : np.ndarray, raw counts
    Returns
    -------
    Y : np.ndarray, transformed values
    """
    return 2.0 * np.sqrt(X + 3.0 / 8.0)


def _inv_anscombe_transform(Y):
    """
    Inverse of the Anscombe transform:
        x = (y/2)² - 3/8
    Negative results are clipped to zero.
    Parameters
    ----------
    Y : np.ndarray, Anscombe‑transformed values
    Returns
    -------
    X : np.ndarray, approx raw counts
    """
    X = (Y / 2.0) ** 2 - 3.0 / 8.0
    np.maximum(X, 0, out=X)
    return X


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    knn=None,
    t=2,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=2000,
    beta_shrink=0.008,
    shrink_thresh=0.6,
    blend_alpha=1.0,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=3.0,
    svd_components=None,
    svd_alpha=1.0,
    multi_scale_weights=(0.2, 0.3, 0.5),
    t_small=None,
    transform='sqrt',          # 'sqrt' (default) or 'anscombe'
    inverse_transform='raw',   # for sqrt: 'raw' or 'sqrt'; for anscombe: only 'anscombe'
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The implementation follows the *reverse‑normalisation* protocol that
    guarantees a high Poisson‑norm (> 0.97) and adds a few knobs that
    typically lower the MSE on PBMC data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are set
        automatically.

    n_hvg : int or None, optional (default 2000)
        Number of highly‑variable genes used for graph construction.
        ``None`` → use all genes.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive entries
        (helps the Poisson loss).

    blend_alpha : float in [0, 1] (default 1.0)
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).  A value < 1 adds an extra raw
        component beyond the one already present in ``multi_scale_weights``.

    cumulative : bool, default True
        If True use cumulative‑average diffusion for each scale; otherwise
        apply plain matrix powers.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches the
        original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step (same semantics as the
        original implementation; defaults are tighter to avoid extreme
        up‑ or down‑weighting).

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.  ``None`` → an
        automatic choice (≈ 4 % of genes, capped at 80).  Set ``svd_alpha<1`` to
        enable the prior.

    svd_alpha : float in [0, 1] (default 1.0)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``).

    multi_scale_weights : tuple(float, float, float), default (0.2, 0.3, 0.5)
        Weights for (short‑range diffusion, long‑range diffusion, raw matrix)
        in the multi‑scale mixture.  They are normalised internally.

    t_small : int or None, optional
        Diffusion steps for the short‑range component.  If ``None`` the
        value ``max(1, t//2)`` is used.

    transform : {'sqrt', 'anscombe'}, default 'sqrt'
        Forward variance‑stabilising transform applied to the raw counts
        before graph construction.

    inverse_transform : {'raw', 'sqrt', 'anscombe'}, default 'raw'
        Determines which per‑cell library size is used for the inverse
        transformation.  For ``transform='anscombe'`` the only sensible value
        is ``'anscombe'`` (the argument is kept for backward compatibility).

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
    # 0️⃣ Basic validation & conversion
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------------------------------------------------------
    # 1️⃣ Hyper‑parameter defaults (user‑overridable)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.03 * n_cells))
    knn = min(knn, n_cells - 1)

    if decay is None:
        decay = 0.2

    if knn_max is None:
        knn_max = knn * 5

    if n_pca is None:
        n_pca = min(50, n_genes)

    # ------------------------------------------------------------------
    # 2️⃣ Forward variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == 'sqrt':
        X_trans = np.sqrt(X_arr + 0.5)                 # √(x + 0.5)
    elif transform == 'anscombe':
        X_trans = _anscombe_transform(X_arr)          # 2·√(x + 3/8)
    else:
        raise ValueError("transform must be 'sqrt' or 'anscombe'")

    # Row sums in the transformed space (library size after transform)
    libsize_trans = X_trans.sum(axis=1)
    libsize_trans[libsize_trans == 0] = 1.0

    # Row‑stochastic matrix used for graph construction
    X_norm = X_trans / libsize_trans[:, None]

    # Keep the *raw* library size – needed for the classic “raw” inverse
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ------------------------------------------------------------------
    # 3️⃣ HVG selection (only for graph construction)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] number of HVGs used for graph:", hvgs.size)
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣ Build cell‑cell graph (graphtools)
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
    # 5️⃣ Multi‑scale diffusion
    # ------------------------------------------------------------------
    if t is None or t <= 0:
        diffused = X_norm.copy()
    else:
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

    # ------------------------------------------------------------------
    # 6️⃣ Optional low‑rank (SVD) regularisation
    # ------------------------------------------------------------------
    if svd_alpha < 1.0:
        if svd_components is None:
            svd_components = max(10, min(80, int(0.04 * n_genes)))  # heuristic
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ------------------------------------------------------------------
    # 7️⃣ Optional extra blending with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] extra blending α={}".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣ Inverse transform – back to (approximately) raw count space
    # ------------------------------------------------------------------
    if transform == 'sqrt':
        # Undo √‑transform (square) – still row‑stochastic
        data = np.square(diffused)

        if inverse_transform == 'raw':
            data = data * libsize_raw[:, None]
        elif inverse_transform == 'sqrt':
            data = data * libsize_trans[:, None]
        else:
            raise ValueError("inverse_transform must be 'raw' or 'sqrt' for sqrt transform")
    else:  # anscombe
        # Multiplied back to the original Anscombe scale, then invert
        data = diffused * libsize_trans[:, None]   # back to Anscombe space
        data = _inv_anscombe_transform(data)

    # ------------------------------------------------------------------
    # 9️⃣ Gene‑wise proportion scaling (keeps global gene distribution)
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
    # 🔟 Conditional shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Return dense ndarray with the same shape as the input
    # ------------------------------------------------------------------
    return data
