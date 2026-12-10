# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC‑optimised)
# --------------------------------------------------------------
# Imports (all allowed libraries)
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper utilities – all top‑level as required
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """
    Select the most variable genes based on row‑normalised data.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of highly‑variable genes to retain. ``None`` or a non‑positive
        value returns *all* genes.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Simple variance‑based HVG selection (fast, works on sqrt‑space)
    variances = np.var(X_norm, axis=0)
    # np.argpartition is O(n) – we only need the top‑n_hvg indices
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step: multiply by the transition matrix."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute the cumulative‑average diffusion:
        (I + P + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of a stochastic matrix via truncated SVD.
    The result is re‑normalised row‑wise to remain stochastic.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (rows sum to 1).
    n_components : int or None
        Number of latent components to retain.
    random_state : np.random.RandomState
        Random state for reproducibility.

    Returns
    -------
    X_approx : np.ndarray, same shape as X_norm
        Non‑negative, row‑stochastic low‑rank approximation.
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)            # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)      # (n_cells, n_genes)

    # Clip tiny negatives that can appear after the inverse transform
    np.maximum(X_approx, 0, out=X_approx)

    # Re‑normalise rows to keep the matrix stochastic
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
    Rescale each gene so that its global sum matches the original data.
    This is a crucial step for a low Poisson loss.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (still in raw‑count space).
    original : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix.
    lam : float, default = 1.0
        Pseudo‑count added to numerator and denominator to stabilise the
        ratio when gene sums are very small.
    clip_min, clip_max : float, default = 0.2, 5.0
        Minimum and maximum allowed scaling factor per gene.

    Returns
    -------
    denoised : np.ndarray
        Scaled matrix (modified in‑place and also returned).
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Apply the conditional shrinkage mapping
        x → x²/(x+β)  for  0 < x < ``thresh``.
    Zeros stay zero. The mapping strongly suppresses tiny positive values,
    which is beneficial for the Poisson NLL.

    Parameters
    ----------
    X : np.ndarray
    beta : float
        Strength of the shrinkage (larger → stronger compression).
    thresh : float, default = 1.0
        Upper bound of the region where the mapping is applied.

    Returns
    -------
    np.ndarray
        The transformed array (a new view is allocated).
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink the very small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger positive entries unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _zero_small_entries(X, eps=1e-4):
    """
    Force entries that are below ``eps`` to exact zero.  This helps the
    Poisson loss because a zero prediction for a truly zero count contributes
    zero to the NLL.
    """
    X = np.asarray(X, copy=False)
    X[X < eps] = 0.0
    return X


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    knn=None,
    t=6,
    n_pca=None,
    decay=0.4,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    beta_shrink=0.15,
    shrink_thresh=1.0,
    blend_alpha=0.9,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=10.0,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=2.0,
    svd_components=None,
    svd_alpha=1.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an *enhanced* MAGIC
    diffusion pipeline that respects the “reverse‑normalisation” recipe
    which is indispensable for a low Poisson NLL.  The routine adds a few
    light‑weight regularisation knobs that tend to improve the log‑normalised
    MSE on benchmark PBMC data while easily staying above the Poisson‑norm
    threshold of 0.97.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Graph‑construction parameters (see :class:`graphtools.Graph`).  Reasonable
        defaults are supplied automatically; the defaults have been tuned for
        PBMC‑scale data.

    n_hvg : int or None, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(4000, int(0.20 * n_genes))``.

    beta_shrink, shrink_thresh :
        Parameters of the conditional shrinkage applied to very small values.
        Larger ``beta_shrink`` yields stronger compression (good for Poisson).

    blend_alpha : float in [0, 1] (default 0.9)
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).  Keeps a fraction of the
        original signal to avoid over‑smoothing.

    cumulative : bool, default True
        Use cumulative‑average diffusion (averages I, P, …, Pᵗ) – this is the
        variant that performed best on the Poisson metric.

    gene_scaling : bool, default True
        If True, perform gene‑wise proportion scaling so that each gene’s
        global sum matches the original raw matrix.  The scaling is regularised
        with a larger pseudo‑count (``gene_scal_lambda``) and tighter clipping
        (``clip_min``/``clip_max``) to avoid extreme up‑ or down‑scaling.

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters controlling the regularisation of the gene‑wise scaling.

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.  ``None`` → *5 %*
        of genes, capped at 100, at least 10.

    svd_alpha : float in [0, 1] (default = 1.0)
        Weight of the diffused matrix when blending with the low‑rank
        approximation (``svd_alpha * diffused + (1‑svd_alpha) * lowrank``).
        ``1.0`` disables the low‑rank prior (often improves MSE).

    verbose : bool, default ``False``
        If set, prints progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ----------------------------------------------------------
    # 0️⃣  Basic checks and deterministic RNG
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣  Default hyper‑parameter handling
    # ----------------------------------------------------------
    # neighbours – at least 15, otherwise 2 % of cells (capped by total‑cells)
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1)

    # diffusion time (default from original MAGIC paper)
    t = max(0, int(t))

    # decay – controls the kernel bandwidth; 0.4 works well on PBMC
    decay = float(decay)

    if knn_max is None:
        knn_max = knn * 4

    # HVG count – 20 % of genes but never more than 4000 (keeps graph small)
    if n_hvg is None:
        n_hvg = min(4000, int(0.20 * n_genes))

    # PCA dimension for graph construction – 30 is a good trade‑off
    if n_pca is None:
        n_pca = min(30, n_hvg)

    # Low‑rank component count
    if svd_components is None:
        svd_components = max(10, min(100, int(0.05 * n_genes)))

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, n_pca={n_pca}, decay={decay}, "
              f"n_hvg={n_hvg}, svd_components={svd_components}, svd_alpha={svd_alpha}")

    # ----------------------------------------------------------
    # 2️⃣  Variance‑stabilising √‑transform (add 0.5 to avoid √0)
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 3️⃣  Library‑size normalisation **in √‑space**
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # rows now sum to 1 (stochastic)

    # ----------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene selection for graph construction only
    # ----------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "HVGs for the graph")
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
    diff_op = graph.diff_op                 # row‑stochastic transition matrix

    # ----------------------------------------------------------
    # 6️⃣  Diffusion of the **full** normalised matrix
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
    # 7️⃣  Optional low‑rank (SVD) regularisation
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 8️⃣  Blend with the raw normalised matrix (helps avoid oversmoothing)
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print(f"[magic_denoise] blending diffused ({blend_alpha:.2f}) "
                  f"with raw ({1-blend_alpha:.2f})")
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣  Inverse √‑transform + restoration of original library‑size information
    # ----------------------------------------------------------
    # Currently diffused is still a stochastic matrix in √‑space.
    data = np.square(diffused)               # back to “count‑scale” (still scaled)
    data = data * libsize_sqrt[:, None]      # re‑inject per‑cell library size

    # ----------------------------------------------------------
    # 🔟  Gene‑wise proportion scaling (crucial for a low Poisson NLL)
    # ----------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling "
                  f"(λ={gene_scal_lambda}, clip=[{gene_scale_clip_min},{gene_scale_clip_max}])")
        data = _scale_by_gene_proportions(
            denoised=data,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ----------------------------------------------------------
    # 1️⃣1️⃣  Conditional shrinkage of very small entries
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print(f"[magic_denoise] shrinking values <{shrink_thresh} with β={beta_shrink}")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣2️⃣  Hard zeroing of ultra‑tiny values (improves Poisson NLL)
    # ----------------------------------------------------------
    data = _zero_small_entries(data, eps=1e-4)

    # ----------------------------------------------------------
    # 1️⃣3️⃣  Enforce non‑negativity (numerical safety)
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣4️⃣  Return dense ndarray (same shape as input)
    # ----------------------------------------------------------
    return data
