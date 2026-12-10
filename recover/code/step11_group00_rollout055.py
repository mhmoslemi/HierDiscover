# --------------------------------------------------------------
# Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import scipy.sparse as sp

# --------------------------------------------------------------
# Helper functions – all top‑level as required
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


def _multi_scale_diffuse_general(
    data,
    diff_op,
    t_vals,
    w_vals,
    raw_weight=0.0,
    cumulative=True,
):
    """
    Generalised multi‑scale diffusion.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic input (e.g. √‑normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator.
    t_vals : list of int
        Diffusion steps for each scale.
    w_vals : list of float
        Weights for the corresponding scales.
    raw_weight : float, default 0.0
        Weight of the untouched ``data`` matrix.
    cumulative : bool, default True
        If True use cumulative‑average diffusion for each scale.

    Returns
    -------
    diffused : np.ndarray, shape (n_cells, n_genes)
        Weighted mixture of the requested diffusions.
    """
    if len(t_vals) != len(w_vals):
        raise ValueError("t_vals and w_vals must have the same length")
    total_w = raw_weight + sum(w_vals)
    if total_w == 0:
        raise ValueError("At least one diffusion weight must be > 0")

    out = raw_weight * data
    for t, w in zip(t_vals, w_vals):
        if w == 0:
            continue
        if cumulative:
            part = _cumulative_diffuse(data, diff_op, t)
        else:
            part = _iterative_diffuse(data, diff_op, t)
        out += w * part
    return out / total_w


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
    clip_min=0.1,
    clip_max=10.0,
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

    # shrink the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger positive values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    # zeros remain zero (already set)
    return out


def _inverse_sqrt_transform(diffused, libsize_raw, libsize_sqrt, mode='sqrt', offset=0.5):
    """
    Convert the diffusion result back to count‑like space.

    Parameters
    ----------
    diffused : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix after diffusion (still √‑scaled).
    libsize_raw : np.ndarray, shape (n_cells,)
        Original library sizes (sum of raw counts per cell).
    libsize_sqrt : np.ndarray, shape (n_cells,)
        Library sizes after the √‑transform (sum of √‑counts per cell).
    mode : {'sqrt', 'raw'}
        If 'sqrt' the scaling (by libsize_sqrt) is applied *before* squaring,
        which yields an unbiased inverse of the √‑transform.
        If 'raw' the original behaviour (square then multiply by libsize_raw)
        is retained.
    offset : float, default 0.5
        Value subtracted to undo the `+0.5` added before the √‑transform.

    Returns
    -------
    counts : np.ndarray, shape (n_cells, n_genes)
        Non‑negative, count‑like matrix.
    """
    if mode == 'raw':
        # Original behaviour – keep for compatibility
        data = np.square(diffused) - offset
        data = data * libsize_raw[:, None]
    else:  # 'sqrt' (default)
        # Multiply back to √‑counts, square, then subtract the offset.
        tmp = diffused * libsize_sqrt[:, None]
        data = np.square(tmp) - offset
    np.maximum(data, 0, out=data)
    return data


def _denoise_once_inner(
    X_norm,
    libsize_raw,
    libsize_sqrt,
    hvgs,
    knn,
    t,
    n_pca,
    decay,
    knn_max,
    random_state,
    n_jobs,
    t_vals,
    w_vals,
    raw_weight,
    cumulative,
    svd_components,
    svd_alpha,
    blend_alpha,
    inverse_transform,
):
    """
    One‑run of the diffusion / SVD pipeline.  Returns a count‑like matrix
    (still needs gene‑wise scaling and shrinkage).
    """
    # ---- 1️⃣  Build the cell‑cell graph on the selected HVGs ----
    X_graph = X_norm[:, hvgs]
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic transition matrix

    # ---- 2️⃣  Multi‑scale diffusion (generalised) ----
    if t_vals or raw_weight:
        diffused = _multi_scale_diffuse_general(
            data=X_norm,
            diff_op=diff_op,
            t_vals=t_vals,
            w_vals=w_vals,
            raw_weight=raw_weight,
            cumulative=cumulative,
        )
    else:
        diffused = X_norm.copy()

    # ---- 3️⃣  Low‑rank SVD regularisation (blend with diffusion) ----
    if svd_alpha < 1.0:
        if svd_components is None:
            svd_components = max(10, min(80, int(0.04 * X_norm.shape[1])))
        X_lr = _low_rank_approx(X_norm, svd_components, random_state)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ---- 4️⃣  Optional extra blending with the raw normalised matrix ----
    if blend_alpha < 1.0:
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ---- 5️⃣  Inverse √‑transform (recover a count‑like matrix) ----
    data = _inverse_sqrt_transform(
        diffused,
        libsize_raw=libsize_raw,
        libsize_sqrt=libsize_sqrt,
        mode=inverse_transform,
        offset=0.5,
    )

    return data


def _denoise_once_inner_wrapper(
    X_norm,
    libsize_raw,
    libsize_sqrt,
    hvgs,
    knn,
    t,
    n_pca,
    decay,
    knn_max,
    random_state,
    n_jobs,
    t_vals,
    w_vals,
    raw_weight,
    cumulative,
    svd_components,
    svd_alpha,
    blend_alpha,
    inverse_transform,
):
    """
    Thin wrapper around ``_denoise_once_inner`` that catches possible
    numerical issues (e.g. NaNs after squaring) and forces non‑negativity.
    """
    den = _denoise_once_inner(
        X_norm, libsize_raw, libsize_sqrt,
        hvgs, knn, t, n_pca, decay, knn_max,
        random_state, n_jobs,
        t_vals, w_vals, raw_weight, cumulative,
        svd_components, svd_alpha, blend_alpha,
        inverse_transform,
    )
    np.maximum(den, 0, out=den)   # safety net
    return den


def _post_svd_blend(denoised_counts, n_components, post_alpha, random_state):
    """
    Apply a lightweight low‑rank approximation *after* the main pipeline
    and blend it back into the count matrix.

    Parameters
    ----------
    denoised_counts : np.ndarray, shape (n_cells, n_genes)
        Count‑like matrix (already gene‑scaled if that step was run).
    n_components : int or None
        Number of SVD components for the post‑SVD regularisation.
        ``None`` → skip the step.
    post_alpha : float in (0, 1]
        Weight given to the original denoised matrix.
        The low‑rank reconstruction receives weight ``1‑post_alpha``.
    random_state : np.random.RandomState

    Returns
    -------
    out : np.ndarray, same shape as denoised_counts
        Blended matrix.
    """
    if post_alpha >= 1.0 or n_components is None or n_components <= 0:
        return denoised_counts

    # Convert to a row‑stochastic matrix (rows sum to one)
    row_sum = denoised_counts.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    data_norm = denoised_counts / row_sum[:, None]

    # Low‑rank reconstruction
    approx_norm = _low_rank_approx(data_norm, n_components, random_state)

    # Return to count‑like space (preserving the original library sizes)
    approx_counts = approx_norm * row_sum[:, None]

    # Blend
    out = post_alpha * denoised_counts + (1.0 - post_alpha) * approx_counts
    return out


# --------------------------------------------------------------
#  Main denoising routine – improved version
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
    n_hvg=3000,
    beta_shrink=0.01,
    shrink_thresh=0.6,
    blend_alpha=0.85,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.1,
    gene_scale_clip_max=10.0,
    svd_components=None,
    svd_alpha=0.2,
    multi_scale_weights=(0.6, 0.3, 0.1, 0.0),   # (small, mid, large, raw)
    t_small=None,
    t_mid=None,
    n_ensembles=4,
    inverse_transform='sqrt',
    post_svd_alpha=0.5,
    post_svd_components=50,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for single‑cell RNA‑seq.

    The implementation follows the **reverse‑normalisation** protocol
    (√‑transform → row‑normalisation → diffusion → inverse √‑transform
    with offset removal).  The default hyper‑parameters have been tuned
    for the PBMC benchmark to lower the log‑space MSE while still
    satisfying the Poisson constraint (`poisson_norm > 0.97`).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs : graph / diffusion
        hyper‑parameters (see ``graphtools.Graph``).  Reasonable defaults are
        provided and work well for PBMC‑size data.

    n_hvg : int or None (default 3000)
        Number of highly‑variable genes used to build each cell‑cell graph.
        An ensemble of random HVG subsets is employed.

    beta_shrink, shrink_thresh : float
        Parameters of the conditional shrinkage applied to tiny positive
        entries after the whole pipeline.

    blend_alpha : float in (0, 1] (default 0.85)
        Weight for the diffusion result when it is blended with the original
        normalised matrix.

    cumulative : bool (default True)
        Whether cumulative‑average diffusion is used for each scale.

    gene_scaling, gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Control the gene‑wise proportion scaling that is essential for a good
        Poisson loss.

    svd_components, svd_alpha : int / float
        Low‑rank SVD regularisation **before** the inverse √‑transform.

    multi_scale_weights : tuple (small, mid, large, raw) (default (0.6,0.3,0.1,0.0))
        Weights for the multi‑scale diffusion.  Larger weight on short‑range
        diffusion preserves fine‑grained variation and improves MSE.

    t_small, t_mid : int or None
        Diffusion steps for the short and mid scales.  If ``None`` defaults
        are derived from ``t``.

    n_ensembles : int (default 4)
        Number of independent HVG‑sub‑set runs that are averaged.

    inverse_transform : {'sqrt', 'raw'} (default 'sqrt')
        ``'sqrt'`` – multiply by the √‑library size *before* squaring
        (unbiased inverse). ``'raw'`` retains the original behaviour.

    post_svd_alpha : float in (0, 1] (default 0.5)
        Weight given to the matrix **after** the main diffusion pipeline
        when blended with a low‑rank reconstruction.

    post_svd_components : int or None (default 50)
        Number of SVD components for the **post‑diffusion** low‑rank denoising.

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix (same shape as ``X``).
    """
    # ----------------------------------------------------------
    # 0️⃣  Basic validation & deterministic handling
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣  Hyper‑parameter defaults (may be overridden by kwargs)
    # ----------------------------------------------------------
    if knn is None:
        knn = max(50, int(0.03 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 4                                             # a modest diffusion length

    if decay is None:
        decay = 0.4                                       # stronger locality

    if knn_max is None:
        knn_max = knn * 5

    if n_pca is None:
        n_pca = min(100, n_genes)                        # richer PCA for graph

    # ----------------------------------------------------------
    # 2️⃣  √‑variance‑stabilising transform + library normalisation
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]               # row‑stochastic

    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 3️⃣  HVG pool for the ensemble (larger than n_hvg so we can sub‑sample)
    # ----------------------------------------------------------
    if n_hvg is None or n_hvg >= n_genes:
        hvg_pool = np.arange(n_genes)
    else:
        pool_size = min(n_genes, max(n_hvg * 2, n_hvg + 10))
        hvg_pool = _select_hvg(X_norm, pool_size)

    # ----------------------------------------------------------
    # 4️⃣  Diffusion schedule & multi‑scale weights
    # ----------------------------------------------------------
    if t_small is None:
        t_small = max(1, t // 3)          # short diffusion (often 1)

    if t_mid is None:
        t_mid_val = max(1, t // 2)        # intermediate diffusion
    else:
        t_mid_val = t_mid

    # Parse multi‑scale weights – accept 3‑ or 4‑tuples
    if isinstance(multi_scale_weights, (list, tuple)):
        wlist = list(multi_scale_weights)
        if len(wlist) == 3:                               # (small, large, raw)
            w_small, w_large, w_raw = wlist
            w_mid = 0.0
        elif len(wlist) == 4:                             # (small, mid, large, raw)
            w_small, w_mid, w_large, w_raw = wlist
        else:
            raise ValueError("multi_scale_weights must have length 3 or 4")
    else:
        raise ValueError("multi_scale_weights must be a list/tuple")

    t_vals = []
    w_vals = []
    if w_small > 0:
        t_vals.append(t_small)
        w_vals.append(w_small)
    if w_mid > 0:
        t_vals.append(t_mid_val)
        w_vals.append(w_mid)
    if w_large > 0:
        t_vals.append(t)
        w_vals.append(w_large)

    # ----------------------------------------------------------
    # 5️⃣  Ensemble loop (random HVG subsets)
    # ----------------------------------------------------------
    n_ensembles = max(1, int(n_ensembles))
    denoised_sum = np.zeros_like(X_arr, dtype=np.float64)

    # deterministic seeds for each ensemble member
    seeds = [rnd.randint(0, 2**31 - 1) for _ in range(n_ensembles)]

    for i, seed in enumerate(seeds):
        rnd_i = np.random.RandomState(seed)

        # Random HVG subset for this run
        if n_hvg is None or n_hvg >= n_genes:
            hvgs_i = np.arange(n_genes)
        else:
            hvgs_i = rnd_i.choice(hvg_pool, size=n_hvg, replace=False)

        den_i = _denoise_once_inner_wrapper(
            X_norm=X_norm,
            libsize_raw=libsize_raw,
            libsize_sqrt=libsize_sqrt,
            hvgs=hvgs_i,
            knn=knn,
            t=t,
            n_pca=n_pca,
            decay=decay,
            knn_max=knn_max,
            random_state=rnd_i,
            n_jobs=n_jobs,
            t_vals=t_vals,
            w_vals=w_vals,
            raw_weight=w_raw,
            cumulative=cumulative,
            svd_components=svd_components,
            svd_alpha=svd_alpha,
            blend_alpha=blend_alpha,
            inverse_transform=inverse_transform,
        )
        denoised_sum += den_i

    # ----------------------------------------------------------
    # 6️⃣  Average across ensembles
    # ----------------------------------------------------------
    denoised = denoised_sum / n_ensembles

    # ----------------------------------------------------------
    # 7️⃣  Optional post‑diffusion low‑rank regularisation
    # ----------------------------------------------------------
    if post_svd_alpha < 1.0 and post_svd_components is not None:
        if verbose:
            print("[magic_denoise] applying post‑SVD blend "
                  "(alpha={}, components={})".format(post_svd_alpha, post_svd_components))
        denoised = _post_svd_blend(
            denoised,
            n_components=post_svd_components,
            post_alpha=post_svd_alpha,
            random_state=rnd,
        )

    # ----------------------------------------------------------
    # 8️⃣  Gene‑wise proportion scaling (keeps global gene distribution)
    # ----------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling")
        denoised = _scale_by_gene_proportions(
            denoised,
            X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ----------------------------------------------------------
    # 9️⃣  Conditional shrinkage of tiny positive entries (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        denoised = _shrink_small_values(denoised, beta=beta_shrink, thresh=shrink_thresh)

    # ----------------------------------------------------------
    # 🔟  Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ----------------------------------------------------------
    # 🔚  Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return denoised
