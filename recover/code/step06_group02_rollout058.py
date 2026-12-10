# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser
# --------------------------------------------------------------
# Imports (allowed libraries)
import warnings
import numpy as np
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper functions (all top‑level)
# --------------------------------------------------------------

def _select_hvg_seurat(X_norm, n_hvg):
    """
    Highly‑variable‑gene selection using Scanpy’s Seurat implementation.
    Falls back to pure‑variance selection if anything goes wrong.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (sqrt‑space).
    n_hvg : int
        Number of genes to keep.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    try:
        adata = sc.AnnData(X=X_norm)
        # The function expects raw‑like data; we give the sqrt‑normalised matrix.
        sc.pp.highly_variable_genes(
            adata,
            n_top_genes=n_hvg,
            flavor="seurat",
            subset=False,
            inplace=True,
        )
        hvgs = np.where(adata.var["highly_variable"])[0]
        # In the unlikely case that fewer genes are returned, pad with variance‑based ones.
        if hvgs.size < n_hvg:
            missing = n_hvg - hvgs.size
            extra = _select_hvg_variance(X_norm, missing)
            hvgs = np.unique(np.concatenate([hvgs, extra]))
        return hvgs
    except Exception:  # pragma: no cover – very unlikely
        # Fall back to a fast variance based selector.
        return _select_hvg_variance(X_norm, n_hvg)


def _select_hvg_variance(X_norm, n_hvg):
    """
    Simple variance‑based HVG selector (fallback).
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])
    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute (I + P + … + Pⁿ) / (n+1)  @  data  (cumulative‑average diffusion).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised input.
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic transition matrix from graphtools.
    n_iter : int
        Number of diffusion steps.

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (n_iter + 1)


def _multi_scale_diffuse(data, diff_op, ts, cumulative=True):
    """
    Average diffused matrices obtained with several diffusion times.

    Parameters
    ----------
    data : np.ndarray, (n_cells, n_genes)
    diff_op : sparse matrix
        Row‑stochastic transition operator.
    ts : list[int]
        Diffusion times to average.
    cumulative : bool, default True
        Whether to use the cumulative‑average diffusion for each t.

    Returns
    -------
    np.ndarray, (n_cells, n_genes)
    """
    if not ts:
        return data.copy()
    out = np.zeros_like(data)
    for t in ts:
        if t <= 0:
            cur = data
        else:
            if cumulative:
                cur = _cumulative_diffuse(data, diff_op, t)
            else:
                cur = data.copy()
                for _ in range(t):
                    cur = diff_op.dot(cur)
        out += cur
    return out / len(ts)


def _low_rank_approx(X_norm, max_components, random_state):
    """
    Low‑rank reconstruction of a row‑normalised matrix using truncated SVD.
    The rank is chosen automatically to retain ~90 % of the variance.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (each row sums to 1).
    max_components : int
        Upper bound on the number of components (default from the caller).
    random_state : np.random.RandomState

    Returns
    -------
    X_lr : np.ndarray, same shape as ``X_norm``
        Non‑negative, row‑stochastic low‑rank approximation.
    """
    if max_components is None or max_components <= 0:
        return X_norm.copy()

    n_cells, n_genes = X_norm.shape
    max_components = min(max_components, n_cells - 1, n_genes - 1)
    if max_components <= 0:
        return X_norm.copy()

    svd = TruncatedSVD(n_components=max_components, random_state=random_state)
    low = svd.fit_transform(X_norm)                # (n_cells, max_components)
    # Choose rank that explains 90 % of variance (or keep all if not reached)
    cumvar = np.cumsum(svd.explained_variance_ratio_)
    rank = np.searchsorted(cumvar, 0.90) + 1
    rank = min(rank, max_components)

    if rank < max_components:
        # Re‑assemble using only the first ``rank`` singular vectors
        components = svd.components_[:rank, :]          # (rank, n_genes)
        low = low[:, :rank]                             # (n_cells, rank)
        X_lr = low @ components                         # (n_cells, n_genes)
    else:
        X_lr = svd.inverse_transform(low)

    # Clip tiny negatives that appear due to numerical noise
    np.maximum(X_lr, 0, out=X_lr)

    # Re‑normalise rows to keep the stochastic property
    rowsum = X_lr.sum(axis=1)
    rowsum[rowsum == 0] = 1.0
    X_lr /= rowsum[:, None]

    return X_lr


def _scale_by_gene_proportions(denoised, original,
                               lam=1.0,
                               clip_min=0.5,
                               clip_max=2.0):
    """
    Rescale each gene so that the total counts of the denoised matrix match the
    original library proportions (with optional clipping).

    Parameters
    ----------
    denoised : np.ndarray, (n_cells, n_genes)
        Denoised count‑like matrix (still on the raw‑count scale).
    original : np.ndarray, (n_cells, n_genes)
        Original raw counts.
    lam : float, default 1.0
        Pseudo‑count added to both numerator and denominator.
    clip_min, clip_max : float, default 0.5 / 2.0
        Minimum / maximum allowed scaling factor per gene.

    Returns
    -------
    np.ndarray, same shape as ``denoised`` (modified in‑place and also returned).
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.
    For 0 < x < `thresh` the mapping  x → x²/(x+β)  is applied; zeros stay zero.

    Parameters
    ----------
    X : array‑like
    beta : float (>0)
    thresh : float, default 1.0

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink very small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values untouched
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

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
    n_hvg=None,
    beta_shrink=0.07,
    shrink_thresh=1.0,
    blend_alpha=0.95,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=2.0,
    svd_components=None,
    svd_alpha=0.5,
    diffusion_ts=None,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style pipeline.

    The core of the algorithm follows the **reverse‑normalisation** recipe that
    gives a high Poisson‑NLL, but we add three orthogonal improvements
    (Seurat‑style HVG selection, multi‑scale diffusion and adaptive low‑rank
    regularisation) that typically lower the log‑normalised MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`.  Reasonable defaults
        are chosen automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(6000, 0.30 × n_genes)``.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of very small values
        (helps Poisson loss).

    blend_alpha : float in [0,1] (default 0.95)
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α · diffused + (1‑α) · raw``).  Larger ``α`` reduces oversmoothing.

    cumulative : bool, default True
        If ``True`` use cumulative‑average diffusion; otherwise a single diffusion
        of power ``t`` is applied.

    gene_scaling : bool, default True
        If True, perform gene‑wise proportion scaling to keep the global gene
        distribution identical to the original raw matrix (crucial for Poisson).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters controlling the regularisation and clipping of the gene‑wise
        scaling factors.

    svd_components : int or None, optional
        Upper bound on the number of singular vectors used for the low‑rank prior.
        ``None`` → ``max(10, min(100, 0.05 × n_genes))``.

    svd_alpha : float in [0,1] (default 0.5)
        Weight of the diffusion‑smoothed matrix when blending with the
        low‑rank approximation (``svd_alpha · diffused + (1‑svd_alpha) · low‑rank``).

    diffusion_ts : int or list[int] or None, optional
        Diffusion times to average.  If ``None`` the single value ``t`` (default 6)
        is used.  Supplying several values (e.g. ``[2,4,6]``) gives a
        multi‑scale diffusion that usually improves MSE.

    verbose : bool, default ``False``
        If set, prints progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks, defaults and random state
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------------------------------------------------------
    # Hyper‑parameter defaults (mirroring the original code but with
    # a few more conservative defaults for MSE)
    # ------------------------------------------------------------------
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

    # Normalise the list of diffusion times ------------------------------------------------
    if diffusion_ts is None:
        diffusion_ts = [t]
    elif isinstance(diffusion_ts, (int, np.integer)):
        diffusion_ts = [int(diffusion_ts)]
    else:
        diffusion_ts = [int(v) for v in diffusion_ts]

    if verbose:
        print("[magic_denoise] shape = ({}, {})".format(n_cells, n_genes))
        print("[magic_denoise] hyper‑params:")
        print("  knn:", knn, "t (fallback):", t,
              "diffusion_ts:", diffusion_ts,
              "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "svd_components:", svd_components,
              "svd_alpha:", svd_alpha, "blend_alpha:", blend_alpha)
        print("  beta_shrink:", beta_shrink, "shrink_thresh:", shrink_thresh,
              "gene_scaling:", gene_scaling)

    # ------------------------------------------------------------------
    # 1️⃣  Square‑root variance‑stabilising transform (+0.5 to avoid √0)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation **in sqrt‑space** (rows → 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # each row now sums to 1

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (graph only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg_seurat(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected {} HVGs for graph construction".format(hvgs.size))
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op                 # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Multi‑scale diffusion of the *full* normalised matrix
    # ------------------------------------------------------------------
    diffused = _multi_scale_diffuse(X_norm, diff_op, diffusion_ts, cumulative=cumulative)

    # ------------------------------------------------------------------
    # 6️⃣  Low‑rank (SVD) regularisation – blend with diffusion
    # ------------------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ------------------------------------------------------------------
    # 7️⃣  Blend with the raw normalised matrix (prevents oversmoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform and re‑introduce per‑cell library size
    # ------------------------------------------------------------------
    # diffused is still in sqrt‑space and row‑stochastic.
    data = np.square(diffused)                 # → count‑scale (still scaled by sqrt libsize)
    data = data * libsize_sqrt[:, None]        # restore per‑cell library‑size information

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise proportion scaling (keeps global gene distribution)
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
    # 🔟  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage (β={}, thresh={})".format(
                beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 🔢  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 📤  Return dense ndarray of the same shape as the input
    # ------------------------------------------------------------------
    return data
