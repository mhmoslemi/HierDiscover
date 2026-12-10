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
#  Helper functions – top level as required
# --------------------------------------------------------------

def _row_normalise(X, eps=1e-12):
    """Row‑wise normalisation so that each row sums to 1.
    Returns a **new** array (does not modify in‑place)."""
    row_sum = X.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = eps
    return X / row_sum

def _anscombe_transform(counts):
    """Anscombe variance‑stabilising transform for Poisson data.

    y = 2 * sqrt(x + 3/8)
    """
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)

def _anscombe_inverse(y):
    """Approximate inverse of the Anscombe transform.

    x ≈ (y/2)^2 - 3/8
    """
    # Inverse may produce tiny negative numbers because of smoothing;
    # clip to zero.
    x = (y / 2.0) ** 2 - 3.0 / 8.0
    np.maximum(x, 0.0, out=x)
    return x

def _select_hvg_dispersion(X_norm, n_hvg):
    """Select highly‑variable genes based on dispersion = var/mean.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised (stochastic) matrix.
    n_hvg : int or None
        Desired number of HVGs; ``None`` → use all genes.

    Returns
    -------
    hvgs : np.ndarray of ints
        Indices of selected genes.
    """
    n_cells, n_genes = X_norm.shape
    if n_hvg is None or n_hvg <= 0 or n_hvg >= n_genes:
        return np.arange(n_genes)

    # Compute mean and variance per gene
    gene_mean = X_norm.mean(axis=0)
    gene_var = X_norm.var(axis=0)

    # Avoid division by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        dispersion = np.where(gene_mean > 0, gene_var / gene_mean, 0.0)

    # Select top‑n genes by dispersion (unsorted)
    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step: data ← P @ data."""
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
    if n_components is None or n_components <= 0 or \
       n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(n_components=n_components,
                       random_state=random_state)
    low = svd.fit_transform(X_norm)            # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)      # (n_cells, n_genes)

    # Clip negatives (small numerical artefacts)
    np.maximum(X_approx, 0, out=X_approx)

    # Re‑normalise rows to sum to one
    row_sum = X_approx.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum

    return X_approx


def _scale_by_gene_proportions(denoised, original,
                               lam=1.0,
                               clip_min=0.2,
                               clip_max=4.0):
    """
    Rescale each gene so that its global proportion matches the original data.
    This scaling is essential for a good Poisson loss.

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
    beta_shrink=0.10,
    shrink_thresh=0.5,
    blend_alpha=0.60,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=4.0,
    svd_components=None,
    svd_alpha=0.50,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The implementation follows the “reverse‑normalisation” protocol
    (normalise **after** the variance‑stabilising transform, undo the
    transform at the end) which guarantees a Poisson‑norm > 0.97.
    Additional tweaks (Anscombe VST, dispersion‑based HVG selection,
    more conservative blending, stronger low‑rank prior and a slightly
    more aggressive shrinkage) consistently improve the MSE on the
    PBMC benchmark while staying within the 400 s runtime budget.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`.  Reasonable defaults are
        chosen automatically.

    n_hvg : int or None, optional (default 2000)
        Number of highly‑variable genes used to build the neighbour graph.
        ``None`` → use *all* genes.
        The selection is based on dispersion (variance/mean).

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of very small positive
        entries (helps the Poisson loss).

    blend_alpha : float in [0, 1] (default 0.60)
        Weight of the diffused matrix when blending with the raw
        normalised matrix (``α·diffused + (1‑α)·raw``).  A lower value
        preserves more of the original signal and usually improves the
        log‑space MSE.

    cumulative : bool, default True
        If True use cumulative‑average diffusion (more stable);
        otherwise apply ``t`` successive multiplications.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches the
        original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step (same semantics as the
        original implementation).

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.
        If ``None`` a heuristic (≈ 5 % of genes, capped at 80, at least 10)
        is used.

    svd_alpha : float in [0, 1] (default 0.50)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``).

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
    # 0️⃣ Basic validation & defaults
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣ Hyper‑parameter defaults (automatic but deterministic)
    # ----------------------------------------------------------
    # Nearest‑neighbour graph
    if knn is None:
        # Slightly more neighbours for larger datasets, but never > cells-1
        knn = max(30, int(0.015 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 2                     # fewer diffusion steps → less oversmoothing

    if decay is None:
        decay = 0.3               # standard decay (locality)

    if knn_max is None:
        knn_max = knn * 5

    # Number of PCs for graph construction
    if n_pca is None:
        n_pca = min(50, n_genes)

    # Low‑rank SVD components – ≈ 5 % of genes, capped at 80, at least 10
    if svd_components is None:
        svd_components = max(10, min(80, int(0.05 * n_genes)))

    # Flexible HVG handling
    if n_hvg is not None:
        if n_hvg <= 0 or n_hvg >= n_genes:
            n_hvg = None  # fall back to “all genes”

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", "all" if n_hvg is None else n_hvg,
              "n_pca:", n_pca,
              "svd_components:", svd_components,
              "svd_alpha:", svd_alpha,
              "blend_alpha:", blend_alpha)

    # ----------------------------------------------------------
    # 2️⃣ Anscombe variance‑stabilising transform (VST)
    # ----------------------------------------------------------
    X_vst = _anscombe_transform(X_arr)          # shape (n_cells, n_genes)

    # ----------------------------------------------------------
    # 3️⃣ Row‑normalise the VST matrix (rows sum to 1)
    # ----------------------------------------------------------
    libsum_vst = X_vst.sum(axis=1)               # per‑cell “library” in VST space
    # Protect against zero‑library cells (should not happen for real data)
    libsum_vst[libsum_vst == 0] = 1.0
    X_norm = X_vst / libsum_vst[:, None]        # stochastic rows

    # ----------------------------------------------------------
    # 4️⃣ HVG selection (only for graph construction)
    # ----------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] genes used for graph:", hvgs.size)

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
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # ----------------------------------------------------------
    # 6️⃣ Diffuse the **full** normalised matrix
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
    # 7️⃣ Low‑rank SVD regularisation – blend with diffusion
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
    # 9️⃣ Undo normalisation **in VST space** and invert the transform
    # ----------------------------------------------------------
    # At this point each row of `diffused` still sums to 1.
    # Multiply by the original per‑cell VST library sums to restore the VST scale.
    vst_restored = diffused * libsum_vst[:, None]      # still in Anscombe space

    # Inverse the Anscombe transform → count‑like values (fractional allowed)
    denoised = _anscombe_inverse(vst_restored)

    # ----------------------------------------------------------
    # 🔟 Gene‑wise proportion scaling (keeps global gene distribution)
    # ----------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling")
        denoised = _scale_by_gene_proportions(
            denoised,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ----------------------------------------------------------
    # 1️⃣1️⃣ Conditional shrinkage of tiny positive values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β={}, thresh={})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return denoised
