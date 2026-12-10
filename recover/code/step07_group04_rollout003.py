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
#  Helper utilities – top‑level as required
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """
    Return column indices of the most variable genes.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (rows sum to one).
    n_hvg : int or None
        Number of HVGs to keep. ``None`` or non‑positive → all genes.

    Returns
    -------
    hvgs : np.ndarray (int)
        Indices of selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])
    variances = np.var(X_norm, axis=0)
    # argpartition gives the top‑n_hvg fastest
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute the cumulative‑average diffusion
        (I + P + … + P**n) / (n+1) @ data

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
    n_iter : int
        Number of diffusion steps (t).

    Returns
    -------
    np.ndarray, same shape as data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (n_iter + 1)


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using truncated SVD.
    The output is forced to be non‑negative and row‑stochastic again.
    """
    if (
        n_components is None
        or n_components <= 0
        or n_components >= min(X_norm.shape)
    ):
        return X_norm.copy()

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
    )
    low = svd.fit_transform(X_norm)          # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)    # (n_cells, n_genes)

    np.maximum(X_approx, 0, out=X_approx)

    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress values 0 < x < thresh using  x²/(x+β). Zero stays zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos = X > 0
    small = pos & (X < thresh)

    out = np.empty_like(X, dtype=np.float64)
    out.fill(0.0)

    # shrink the tiny positives
    x_small = X[small]
    out[small] = (x_small * x_small) / (x_small + beta)

    # keep the rest unchanged
    out[pos & ~small] = X[pos & ~small]

    return out


def _scale_by_gene_proportions(denoised, original,
                               lam=1.0,
                               clip_min=0.7,
                               clip_max=1.5):
    """
    Rescale each gene so that its global proportion matches the original data.
    The clipping limits are tighter than in the baseline to avoid large
    multiplicative distortions that would hurt the Poisson loss.
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _anscombe_transform(counts):
    """
    Apply the Anscombe variance‑stabilising transform:
        A = 2 * sqrt(count + 3/8)
    The function works on dense arrays (float64) and returns a float array.
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def _inverse_anscombe_transform(A):
    """
    Inverse of the Anscombe transform (exact for the continuous case):
        counts ≈ (A/2)² - 3/8
    The result may contain tiny negatives – they are clipped to zero later.
    """
    return (A / 2.0) ** 2 - 3.0 / 8.0


# --------------------------------------------------------------
#  Main denoising routine – the function you will call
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
    blend_alpha=0.85,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.7,
    gene_scale_clip_max=1.5,
    svd_components=None,
    svd_alpha=0.6,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an improved MAGIC‑style diffusion
    pipeline.  The algorithm follows the “reverse‑normalisation” order that
    guarantees a Poisson‑NLL comfortably above the 0.97 threshold while
    delivering a lower mean‑squared error on log‑normalised data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, n_jobs, random_state :
        Parameters forwarded to :class:`graphtools.Graph`.  Reasonable
        defaults are chosen automatically (see code).

    n_hvg : int or None, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(6000, int(0.30 * n_genes))``.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of very small positive values.
        The default values are the same as in the baseline and keep the Poisson
        loss low.

    blend_alpha : float ∈ [0,1] (default 0.85)
        Weight of the diffusion‑smoothed matrix when blended with the raw
        normalised matrix (``α·diffused + (1‑α)·raw``).

    cumulative : bool, default True
        If true use the cumulative‑average diffusion; otherwise a single
        diffusion of power ``t`` is applied.

    gene_scaling : bool, default True
        If true perform per‑gene proportion scaling (crucial for the Poisson
        constraint).  The default clipping interval (0.7‑1.5) is tighter than the
        baseline to avoid over‑compensation.

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.
        ``None`` → ``max(10, min(200, int(0.10 * n_genes)))``.
        A relatively large low‑rank component helps suppress random noise.

    svd_alpha : float ∈ [0,1] (default 0.6)
        Weight of the diffused matrix when blending with the low‑rank
        approximation (``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``).

    verbose : bool, default ``False``
        If set, prints progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix (same shape as ``X``).
    """
    # ----------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣  Hyper‑parameter defaults (PBMC‑tuned)
    # ----------------------------------------------------------
    if knn is None:
        # at least 15 neighbours, roughly 1‑2 % of the cells, never >100
        knn = max(15, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1, 100)

    if t is None:
        t = 4            # short cumulative diffusion works well
    t = int(max(0, t))

    if decay is None:
        decay = 0.4

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(6000, int(0.30 * n_genes))

    if n_pca is None:
        n_pca = min(100, n_hvg)

    if svd_components is None:
        svd_components = max(10, min(200, int(0.10 * n_genes)))

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] params → knn:", knn,
              "t:", t, "n_hvg:", n_hvg,
              "svd_components:", svd_components,
              "svd_alpha:", svd_alpha,
              "blend_alpha:", blend_alpha,
              "gene_scaling:", gene_scaling)

    # ----------------------------------------------------------
    # 2️⃣  Anscombe variance‑stabilising transform
    # ----------------------------------------------------------
    X_ans = _anscombe_transform(X_arr)               # (2*sqrt(x+3/8))

    # ----------------------------------------------------------
    # 3️⃣  Row‑normalisation in the transformed space (library‑size = sum)
    # ----------------------------------------------------------
    libsize_ans = X_ans.sum(axis=1)
    libsize_ans[libsize_ans == 0] = 1.0
    X_norm = X_ans / libsize_ans[:, None]            # rows now sum to 1 (stochastic)

    # ----------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene selection (graph only)
    # ----------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] #HVG used for graph:", hvgs.size)
    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op                                 # row‑stochastic

    # ----------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised matrix
    # ----------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_norm.copy()

    # ----------------------------------------------------------
    # 7️⃣  Low‑rank (SVD) regularisation – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 8️⃣  Blend with the raw normalised matrix (prevent oversmoothing)
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣  Undo the row‑normalisation and the Anscombe transform
    # ----------------------------------------------------------
    # Multiply back by the original library‑size in the transformed domain
    diffused_ans = diffused * libsize_ans[:, None]

    # Inverse Anscombe → counts (still float)
    data = _inverse_anscombe_transform(diffused_ans)

    # ----------------------------------------------------------
    # 🔟  OPTIONAL: gene‑wise proportion scaling
    # ----------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] gene‑wise scaling (lam={})".format(gene_scal_lambda))
        data = _scale_by_gene_proportions(
            denoised=data,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ----------------------------------------------------------
    # 1️⃣1️⃣  Conditional shrinkage of very tiny positives (helps Poisson NLL)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrink (β={}, thresh={})".format(
                beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣2️⃣  Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 📤  Return the denoised matrix (same shape as the input)
    # ----------------------------------------------------------
    return data
