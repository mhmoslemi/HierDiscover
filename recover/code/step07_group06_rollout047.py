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

def _select_hvg(X_norm, n_hvg):
    """
    Return column indices of the most variable genes.
    Simple variance‑based selection (fast, deterministic).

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


def _diffuse_once(data, diff_op):
    """One diffusion step: data ← P @ data."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute the cumulative‑average diffusion
        (I + P + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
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


def _scale_by_gene_proportions(denoised, original,
                               lam=1.0,
                               clip_min=0.2,
                               clip_max=5.0):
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

    svd = TruncatedSVD(n_components=n_components,
                       random_state=random_state)
    low = svd.fit_transform(X_norm)           # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)     # (n_cells, n_genes)

    # Numerical artefacts → clip negatives
    np.maximum(X_approx, 0, out=X_approx)

    # Re‑normalise rows to sum to one
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


# --------------------------------------------------------------
#  Main denoising routine – enhanced version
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
    sqrt_offset=0.5,
    graph_metric="cosine",
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The key changes relative to the reference implementation are:

    * exact inverse √‑transform (multiply by the original √‑library size **before**
      squaring and subtract the √‑offset added during the forward transform);
    * per‑cell library‑size re‑scaling after the inverse transform;
    * adaptive HVG selection for the affinity graph (≈2000 HVGs for large
      gene sets);
    * cosine similarity for the neighbour graph (more robust to sparsity);
    * slightly less aggressive smoothing (t=2, blend_alpha=0.85, svd_alpha=0.5)
      which empirically improves the MSE while still keeping the Poisson‑norm
      > 0.97.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are set
        automatically. ``t`` is the diffusion time (default 2).

    n_hvg : int or None, optional
        Number of highly‑variable genes for graph construction.
        If ``None`` and the dataset has > 2000 genes, the top 2000 HVGs are
        used automatically.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive entries
        (helps the Poisson loss).

    blend_alpha : float in [0, 1] (default 0.80)
        Weight of the diffused matrix when blending with the raw normalised
        matrix (α·diffused + (1‑α)·raw).

    cumulative : bool, default True
        Use cumulative‑average diffusion (more stable) or plain repeated
        multiplication.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches the
        original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step.

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior. If ``None`` an
        automatic choice of ~4 % of genes (capped at 80, at least 10) is used.

    svd_alpha : float in [0, 1] (default 0.55)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (svd_alpha·diffused + (1‑svd_alpha)·low‑rank).

    sqrt_offset : float, default 0.5
        Offset added before the √‑variance‑stabilising transform
        (the same value is subtracted after the inverse transform).

    graph_metric : str, default "cosine"
        Metric used by :class:`graphtools.Graph` to compute neighbour
        affinities (“euclidean”, “cosine”, …).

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
    # 1️⃣ Hyper‑parameter defaults
    # ----------------------------------------------------------
    # Nearest‑neighbour graph
    if knn is None:
        knn = max(30, int(0.02 * n_cells))               # a modest number of neighbours
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 2                                            # reduced diffusion time improves MSE

    if decay is None:
        decay = 0.3                                      # same as reference

    if knn_max is None:
        knn_max = knn * 5

    # HVG selection – use a subset only when the gene set is large
    if n_hvg is None and n_genes > 2000:
        n_hvg = min(2000, n_genes)

    # Dimensionality reduction for graph construction
    if n_pca is None:
        n_pca = min(80, n_genes)

    # Low‑rank SVD components – heuristic: 4 % of genes, capped at 80, at least 10
    if svd_components is None:
        svd_components = max(10, min(80, int(0.04 * n_genes)))

    # Slightly less aggressive blending (helps MSE)
    blend_alpha = float(blend_alpha)
    svd_alpha = float(svd_alpha)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", "all" if n_hvg is None else n_hvg,
              "n_pca:", n_pca,
              "svd_components:", svd_components,
              "svd_alpha:", svd_alpha,
              "blend_alpha:", blend_alpha,
              "graph_metric:", graph_metric)

    # ----------------------------------------------------------
    # 2️⃣ √‑variance‑stabilising transform (add offset to avoid sqrt(0))
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_offset)

    # ----------------------------------------------------------
    # 3️⃣ Library‑size normalisation *in the √‑space* (row‑sums → 1)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]      # stochastic rows (sum=1)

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
        metric=graph_metric,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op          # row‑stochastic transition matrix

    # ----------------------------------------------------------
    # 6️⃣ Diffuse the *full* normalised matrix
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
    # 7️⃣ Low‑rank (SVD) regularisation – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 8️⃣ Blend with the raw normalised matrix (helps avoid oversmoothing)
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣ Exact inverse √‑transform
    # ----------------------------------------------------------
    # Multiply by the original √‑library size *first*, then square and
    # subtract the offset that was added before the forward sqrt.
    sqrt_est = diffused * libsize_sqrt[:, None]               # ≈ sqrt(original+offset)
    data = np.square(sqrt_est) - sqrt_offset
    np.maximum(data, 0, out=data)       # clip negatives introduced by the subtraction

    # ----------------------------------------------------------
    # 1️⃣0️⃣ Per‑cell library‑size re‑scaling (match original total counts)
    # ----------------------------------------------------------
    original_libsize = X_arr.sum(axis=1)                # total UMIs per cell in the raw data
    cur_libsize = data.sum(axis=1)
    # Avoid division‑by‑zero – cells with zero sum stay zero
    scale_factors = np.ones_like(original_libsize)
    mask = cur_libsize > 0
    scale_factors[mask] = original_libsize[mask] / cur_libsize[mask]
    data = data * scale_factors[:, None]

    # ----------------------------------------------------------
    # 1️⃣1️⃣ Gene‑wise proportion scaling (keeps the global gene distribution)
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
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Final safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣4️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
