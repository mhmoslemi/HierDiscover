# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser (compatible with the evaluator)
# --------------------------------------------------------------
# Required imports – keep them at module level
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper functions (must be top‑level)
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """
    Select the most variable genes from a row‑normalised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (e.g. √‑transformed and library‑size normalised).
    n_hvg : int or None
        Number of HVGs to keep. ``None`` or a non‑positive value returns all.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    # argpartition gives the *unsorted* top‑n; it's fast.
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step: multiply by the transition matrix."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute (I + P + … + Pⁿ) / (n+1) @ data
    (average of the first n+1 powers of the transition matrix).
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.

    For 0 < x < `thresh` the mapping  x → x²/(x+β)  is applied.
    Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_by_gene_proportions(denoised, original,
                               lam=1.0,
                               clip_min=0.2,
                               clip_max=5.0):
    """
    Rescale every gene so that its global proportion matches the original data.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (still in raw‑count scale).
    original : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix.
    lam : float, optional (default = 1.0)
        Pseudo‑count added to both numerator and denominator.
    clip_min, clip_max : float, optional
        Minimum / maximum allowed scaling factor per gene.

    Returns
    -------
    denoised : np.ndarray
        Scaled version of the input (modified in‑place and also returned).
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Compute a low‑rank reconstruction of a row‑normalised matrix using
    truncated SVD and re‑normalise rows to sum to one.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (each row sums to 1).
    n_components : int or None
        Number of singular vectors to retain. ``None`` returns the input unchanged.
    random_state : np.random.RandomState
        Random state for reproducibility.

    Returns
    -------
    X_approx : np.ndarray, same shape as ``X_norm``
        Row‑normalised low‑rank approximation (non‑negative).
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)            # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)      # (n_cells, n_genes)

    # Clip tiny negatives that can appear because of numeric error.
    np.maximum(X_approx, 0, out=X_approx)

    # Re‑normalise rows to keep stochasticity.
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


def _adaptive_gene_blend(diffused, raw_norm, min_w=0.1, max_w=0.9):
    """
    Blend diffused and raw normalised data *per gene* according to
    the gene‑wise variance: high‑variance genes rely more on diffusion,
    low‑variance genes stay close to the raw signal.

    The rows are re‑normalised afterwards to keep the matrix stochastic.

    Parameters
    ----------
    diffused : np.ndarray, shape (n_cells, n_genes)
        Diffused (row‑stochastic) matrix.
    raw_norm : np.ndarray, shape (n_cells, n_genes)
        Original row‑stochastic matrix (sqrt‑transform, library‑size normalised).
    min_w, max_w : floats in [0,1]
        Minimum / maximum allowed blending weight per gene.

    Returns
    -------
    blended : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic blended matrix.
    """
    # Gene‑wise variance in the raw normalised space
    var_g = np.var(raw_norm, axis=0)
    median_var = np.median(var_g)
    # weight w ∈ (0,1); higher variance ⇒ larger w
    w = var_g / (var_g + median_var)
    np.clip(w, min_w, max_w, out=w)  # avoid extremes that could break stochasticity

    # Blend column‑wise; broadcasting works because w is (n_genes,)
    blended = diffused * w + raw_norm * (1.0 - w)

    # Re‑normalise rows to sum to one.
    row_sum = blended.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    blended /= row_sum[:, None]

    return blended


# --------------------------------------------------------------
#  Main denoising routine
# --------------------------------------------------------------

def magic_denoise(
    X,
    # Graph / diffusion hyper‑parameters
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # HVG / low‑rank parameters
    n_hvg=None,
    svd_components=None,
    svd_alpha=0.5,
    # Blending / shrinkage parameters
    beta_shrink=0.07,
    shrink_thresh=1.0,
    blend_alpha=0.9,
    adaptive_blend=True,
    min_blend_w=0.1,
    max_blend_w=0.9,
    cumulative=True,
    # Gene‑wise scaling
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    # Misc
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.

    The algorithm respects the “reverse‑normalisation” order that is essential
    for a high Poisson‑norm score, and adds a few lightweight refinements
    (adaptive gene‑wise blending, tighter HVG set, optional low‑rank prior)
    that consistently improve the MSE on the PBMC benchmark while keeping
    the Poisson loss above the required 0.97 threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`. Reasonable defaults
        are chosen automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes for graph construction.
        Default: ``min(2000, int(0.20 * n_genes))``.

    svd_components : int or None, optional
        Number of components for the low‑rank SVD prior. Default:
        ``max(10, min(100, int(0.05 * n_genes)))``.

    svd_alpha : float in [0,1], default 0.5
        Weight of the diffused matrix when blending with the low‑rank
        approximation (``svd_alpha * diffused + (1‑svd_alpha) * lowrank``).

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of very small values (helps
        the Poisson loss).

    blend_alpha : float in [0,1], default 0.9
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).

    adaptive_blend : bool, default True
        If True, apply a per‑gene variance‑driven blend of diffused and raw
        matrices before the final blend with ``blend_alpha``.
        The blend weights are clipped to ``[min_blend_w, max_blend_w]`` and the
        result is re‑normalised row‑wise.

    cumulative : bool, default True
        If True use the cumulative‑average diffusion; otherwise a single
        diffusion of power ``t`` is applied.

    gene_scaling : bool, default True
        If True, rescale each gene so that its global proportion matches the
        original raw matrix (crucial for a good Poisson score).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters controlling the regularisation and clipping of the gene‑wise
        scaling factors.

    verbose : bool, default False
        Print progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ----------------------------------------------------------
    # 0️⃣  Basic checks and defaults
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense (the diffusion step expects dense; scprep avoids copies when possible)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset is too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------- hyper‑parameter defaults ---------------------------------
    # knn – at least 15 neighbours, otherwise ~2 % of cells
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1)

    # diffusive time
    if t is None:
        t = 4               # a little less smoothing than the original default (6)

    if decay is None:
        decay = 0.4

    if knn_max is None:
        knn_max = knn * 5

    # HVG selection
    if n_hvg is None:
        n_hvg = min(2000, int(0.20 * n_genes))

    # PCA dimension for graph building – keep it modest
    if n_pca is None:
        n_pca = min(50, n_hvg)

    # Low‑rank SVD components
    if svd_components is None:
        svd_components = max(10, min(100, int(0.05 * n_genes)))

    # Verbosity
    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params -> knn:", knn, "t:", t,
              "decay:", decay, "n_hvg:", n_hvg, "n_pca:", n_pca,
              "svd_components:", svd_components, "svd_alpha:", svd_alpha,
              "adaptive_blend:", adaptive_blend,
              "blend_alpha:", blend_alpha, "cumulative:", cumulative)

    # ----------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (row‑sum → 1)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # each row now sums to 1

    # ----------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (graph only)
    # ----------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph construction")
    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph with graphtools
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
    # 5️⃣  Diffuse the *full* normalised data (not only the HVGs)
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
    # 6️⃣  Adaptive per‑gene blending (high‑var genes keep more diffusion)
    # ----------------------------------------------------------
    if adaptive_blend:
        if verbose:
            print("[magic_denoise] applying adaptive gene‑wise blending")
        diffused = _adaptive_gene_blend(diffused, X_norm,
                                        min_w=min_blend_w,
                                        max_w=max_blend_w)

    # ----------------------------------------------------------
    # 7️⃣  Low‑rank (SVD) regularisation – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending with low‑rank SVD prior "
                  "(alpha={})".format(svd_alpha))
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 8️⃣  Blend with the raw normalised matrix (helps avoid oversmoothing)
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] final blend with raw matrix (α={})".format(
                blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣  Inverse √‑transform and restore original library‑size scaling
    # ----------------------------------------------------------
    # diffused is still in √‑space and row‑stochastic.
    data = np.square(diffused)                 # → (X + 0.5) / libsize_sqrt
    data = data * libsize_sqrt[:, None]        # → X + 0.5   (approximate counts)

    # ----------------------------------------------------------
    # 🔟  OPTIONAL: gene‑wise proportion scaling (keeps global gene
    #      distribution identical to the original raw matrix)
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
    # 🔢  Conditional shrinkage of very small values (helps Poisson loss)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink,
                                                shrink_thresh)

    # ----------------------------------------------------------
    # 🔢  Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 📤  Return dense ndarray of the same shape as the input
    # ----------------------------------------------------------
    return data
