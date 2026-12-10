# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (MSE‑optimised)
# --------------------------------------------------------------

# Required imports
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
# Helper functions (all top‑level, as required)
# --------------------------------------------------------------

def _select_hvg_dispersion(X_norm, n_hvg):
    """
    Select highly‑variable genes using dispersion = var / (mean + eps).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised matrix (e.g. √‑transformed and library normalised).
    n_hvg : int or None
        Number of HVGs to keep. ``None`` → keep all.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # Compute mean and variance per gene
    gene_mean = X_norm.mean(axis=0)
    gene_var = X_norm.var(axis=0)

    eps = 1e-12
    dispersion = gene_var / (gene_mean + eps)

    # Select top‑dispersion genes
    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step: multiply by the transition matrix."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute (I + P + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _shrink_small_values_conditional(X, beta, thresh=0.8):
    """
    Very small positive entries (0 < x < thresh) are mapped to
    x² / (x + beta).  Zeros stay zero.

    This strongly discourages spurious tiny values that hurt the Poisson loss.
    """
    X = np.asarray(X, dtype=np.float32, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float32)

    # shrink the tiny values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger positive values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=0.5,
    clip_min=0.2,
    clip_max=5.0,
):
    """
    Rescale each gene so that its global sum matches the original data.
    The pseudocount ``lam`` stabilises the ratio for very low‑expressed genes.
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float32)
    den_gene_sum = denoised.sum(axis=0).astype(np.float32)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Truncated SVD low‑rank approximation of a row‑stochastic matrix.
    The output is again row‑stochastic (rows sum to one) and non‑negative.
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm='randomized',
    )
    low = svd.fit_transform(X_norm)          # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)    # (n_cells, n_genes)

    # Clip negatives caused by numerical noise
    np.maximum(X_approx, 0, out=X_approx)

    # Re‑normalise rows to be stochastic
    row_sum = X_approx.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum

    return X_approx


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
    beta_shrink=0.05,
    shrink_thresh=0.8,
    blend_alpha=0.85,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=0.5,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,
    svd_alpha=0.4,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an improved
    MAGIC‑style pipeline.

    The routine follows the “reverse‑normalisation” recipe that
    guarantees a very high Poisson score, while the extra low‑rank
    prior, dispersion‑based HVG selection and per‑cell count
    restoration lower the MSE compared with the reference
    implementation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are
        chosen automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(8000, int(0.40 * n_genes))``.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive values.

    blend_alpha : float in [0, 1] (default 0.85)
        Weight of the diffused matrix when blending with the raw
        normalised matrix (``α * diffused + (1‑α) * raw``).

    cumulative : bool, default True
        Use cumulative‑average diffusion (more stable for a range of *t*).

    gene_scaling : bool, default True
        Perform gene‑wise proportion scaling (crucial for Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters for the proportional scaling step.

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.
        ``None`` → ``min(200, int(0.10 * n_genes))`` (capped at 200).

    svd_alpha : float in [0, 1] (default 0.4)
        Weight of the diffused matrix when blending with the low‑rank
        reconstruction (``svd_alpha * diffused + (1‑svd_alpha) * low‑rank``).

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
    # 0️⃣ Basic checks and defaults
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    # Work in float32 to stay fast and memory‑efficient
    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset is too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults --------------------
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
        n_hvg = min(8000, int(0.40 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    if svd_components is None:
        svd_components = max(10, min(200, int(0.10 * n_genes)))

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑parameters:",
              f"knn={knn}, t={t}, n_pca={n_pca}, decay={decay},",
              f"n_hvg={n_hvg}, svd_components={svd_components},",
              f"svd_alpha={svd_alpha}, blend_alpha={blend_alpha}")

    # ----------------------------------------------------------
    # 1️⃣ √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5).astype(np.float32)

    # ----------------------------------------------------------
    # 2️⃣ Library‑size normalisation *in the √‑space* (row‑sum → 1)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1, keepdims=True)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt                      # rows sum to 1

    # ----------------------------------------------------------
    # 3️⃣ HVG selection (dispersion based) – used **only** for graph
    # ----------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 4️⃣ Build the cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op          # row‑stochastic transition matrix

    # ----------------------------------------------------------
    # 5️⃣ Diffuse the *full* normalised data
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
    # 6️⃣ Low‑rank (SVD) regularisation – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 7️⃣ Blend with the raw normalised matrix (helps avoid oversmoothing)
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused with raw (α={})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 8️⃣ Inverse √‑transform **and** enforce per‑cell library size
    # ----------------------------------------------------------
    # Square the diffusion result (still in √‑space)
    data = np.square(diffused)                     # shape (n_cells, n_genes)

    # Restore each cell’s original total count exactly
    original_row_sum = X_arr.sum(axis=1, keepdims=True)   # (n_cells, 1)
    # Avoid division by zero for empty cells
    row_sq_sum = data.sum(axis=1, keepdims=True)
    row_sq_sum[row_sq_sum == 0] = 1.0
    scaling_factors = original_row_sum / row_sq_sum
    data = data * scaling_factors

    # ----------------------------------------------------------
    # 9️⃣ Gene‑wise proportion scaling (keeps global gene distribution)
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
    # 🔟 Conditional shrinkage of tiny values (helps Poisson loss)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(
            data, beta_shrink, shrink_thresh
        )

    # ----------------------------------------------------------
    # 🔢 Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 📤 Return dense ndarray (float32) with same shape as input
    # ----------------------------------------------------------
    return data
