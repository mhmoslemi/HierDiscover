# --------------------------------------------------------------
#  Improved MAGIC‑style denoiser
# --------------------------------------------------------------

# --------------------------------------------------------------
#  Imports
# --------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper functions (must stay at top level)
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """
    Select highly‑variable genes (HVGs) from a row‑normalised matrix.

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
    # argpartition is O(n) and returns the top‑n indices unsorted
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


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.2,
    clip_max=5.0,
):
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
    Low‑rank reconstruction of a row‑normalised matrix using truncated SVD.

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
    low = svd.fit_transform(X_norm)          # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)    # (n_cells, n_genes)
    np.maximum(X_approx, 0, out=X_approx)

    # re‑normalise rows to keep the matrix stochastic
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


def _invert_sqrt_transform(normalised, libsize_sqrt):
    """
    Undo the √‑variance‑stabilising transform.

    The “reverse normalisation” used by MAGIC is:
        (normalised * libsize_sqrt)² − 0.5

    Parameters
    ----------
    normalised : np.ndarray, shape (n_cells, n_genes)
        Matrix after diffusion, still in the √‑normalised space.
    libsize_sqrt : np.ndarray, shape (n_cells,)
        Row‑wise sum of the original √‑transformed counts.

    Returns
    -------
    counts : np.ndarray, shape (n_cells, n_genes)
        Approximate raw count matrix (still float, non‑negative).
    """
    # broadcasting multiply each row by its libsize factor
    scaled = normalised * libsize_sqrt[:, None]
    counts = np.square(scaled) - 0.5
    # numerical safety – any tiny negative values become zero
    np.maximum(counts, 0.0, out=counts)
    return counts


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
    blend_alpha=0.85,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=2.0,
    svd_components=None,
    svd_alpha=0.4,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion
    pipeline with a few additional tweaks that improve log‑normalised MSE
    while easily satisfying the Poisson‑norm constraint.

    The algorithm follows the **reverse‑normalisation** recipe that is
    essential for a high Poisson score:

    1. √‑transform (`sqrt(x + 0.5)`) → variance stabilisation.
    2. Row‑normalise the √‑matrix (each cell sums to 1).
    3. Build a k‑NN graph on the most‑variable genes.
    4. Diffuse the *full* normalised matrix.
    5. Blend the diffused matrix with a low‑rank SVD prior.
    6. Blend again with the raw normalised matrix (controlled by `blend_alpha`).
    7. Invert the √‑transform **correctly**: (M·L)² − 0.5.
    8. Gene‑wise proportional scaling (keeps the global gene distribution).
    9. Conditional shrinkage of very small values (helps Poisson loss).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`. Reasonable defaults
        are chosen automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, int(0.30 * n_genes))``.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive entries
        (helps Poisson loss).

    blend_alpha : float in [0, 1] (default 0.85)
        Weight of the diffused matrix when blending with the raw normalised
        matrix: ``α·diffused + (1‑α)·raw``.

    cumulative : bool, default True
        If ``True`` use the cumulative‑average diffusion; otherwise a single
        diffusion of power ``t`` is applied.

    gene_scaling : bool, default True
        If ``True`` perform gene‑wise proportion scaling (crucial for a high
        Poisson score).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters controlling the regularisation and clipping of the gene‑wise
        scaling factors.

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.
        ``None`` → ``max(10, int(0.03 * n_genes))`` (capped at 200).

    svd_alpha : float in [0, 1] (default 0.4)
        Weight of the diffusion‑smoothed matrix when blending with the
        low‑rank approximation (``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``).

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
    # 0️⃣  Basic checks & conversion to dense float64 array
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults --------------------
    # knn – favour a modest neighbourhood (≈30).  Cap at n_cells‑1.
    if knn is None:
        # For very small data sets use ~15 % of cells, otherwise cap at 30.
        if n_cells <= 200:
            knn = max(5, int(0.15 * n_cells))
        else:
            knn = 30
    knn = min(knn, n_cells - 1)

    # diffusion time (cumulative average)
    if t is None:
        t = 4  # typical value used in the original MAGIC paper

    if decay is None:
        decay = 0.4

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(3000, int(0.30 * n_genes))

    if n_pca is None:
        # Keep PCA modest – 50 dimensions is enough for a good graph.
        n_pca = min(50, n_hvg)

    if svd_components is None:
        svd_components = max(10, min(200, int(0.03 * n_genes)))

    if verbose:
        print("[magic_denoise] data shape =", X_arr.shape)
        print("[magic_denoise] hyper‑parameters:")
        print("   knn =", knn, "t =", t, "n_pca =", n_pca,
              "decay =", decay, "knn_max =", knn_max)
        print("   n_hvg =", n_hvg, "svd_components =", svd_components)
        print("   svd_alpha =", svd_alpha, "blend_alpha =", blend_alpha)
        print("   gene_scaling =", gene_scaling,
              "gene_scal_lambda =", gene_scal_lambda,
              "gene_scale_clip =", (gene_scale_clip_min, gene_scale_clip_max))
        print("   beta_shrink =", beta_shrink, "shrink_thresh =", shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣  √‑variance stabilising transform (add 0.5 to avoid sqrt(0))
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
    # 4️⃣  Build cell–cell graph with graphtools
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
    # 5️⃣  Diffuse the *full* normalised matrix (not only the HVGs)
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
    # 6️⃣  Low‑rank (SVD) regularisation – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 7️⃣  Blend with the raw normalised matrix (helps avoid oversmoothing)
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 8️⃣  Inverse √‑transform (correct formulation) and restore library size
    # ----------------------------------------------------------
    # At this point `diffused` is still in the √‑normalised space.
    # The proper inverse transformation is (diffused * libsize_sqrt)² – 0.5.
    data = _invert_sqrt_transform(diffused, libsize_sqrt)

    # ----------------------------------------------------------
    # 9️⃣  OPTIONAL: gene‑wise proportion scaling (keeps global gene distribution)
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
    # 🔟  Conditional shrinkage of very small values (helps Poisson loss)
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
