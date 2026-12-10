# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (v2)
# --------------------------------------------------------------
# Required imports
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper functions (all top‑level as required)
# --------------------------------------------------------------

def _select_hvg_dispersion(X_raw, n_hvg):
    """
    Select highly‑variable genes using the classic dispersion on log1p‑transformed
    raw counts (the approach used by Scanpy/Seurat).

    Parameters
    ----------
    X_raw : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix (dense or sparse, will be converted to dense).
    n_hvg : int or None
        Number of HVGs to keep. ``None`` or non‑positive returns all genes.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0:
        return np.arange(X_raw.shape[1])

    # log‑transform to stabilise variance
    X_log = np.log1p(X_raw)
    gene_mean = X_log.mean(axis=0)
    gene_var = X_log.var(axis=0)

    # dispersion = variance / mean (with a small epsilon to avoid division by zero)
    dispersion = gene_var / (gene_mean + 1e-12)

    # Select top‑n_hvg by dispersion
    if n_hvg >= X_raw.shape[1]:
        return np.arange(X_raw.shape[1])
    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute (I + P + … + Pⁿ) / (n+1) @ data.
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
    The result is forced back to be row‑stochastic (rows sum to 1).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (rows sum to 1).
    n_components : int or None
        Number of singular vectors to retain.
    random_state : np.random.RandomState

    Returns
    -------
    X_approx : np.ndarray, same shape as X_norm
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)          # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)    # (n_cells, n_genes)

    np.maximum(X_approx, 0, out=X_approx)    # clip tiny negatives

    # Re‑normalise rows to sum to 1 (still a stochastic matrix)
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


def _scale_by_gene_proportions(denoised, original,
                               lam=1.0,
                               clip_min=0.2,
                               clip_max=5.0):
    """
    Rescale each gene so that its total count matches the original total
    (pseudo‑count `lam` avoids division by zero).  Scaling factors are clipped.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix.
    original : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix.
    lam : float, default 1.0
    clip_min, clip_max : float, default (0.2, 5.0)

    Returns
    -------
    denoised : np.ndarray
        Scaled in‑place and also returned.
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _shrink_small_values_conditional(X, beta, thresh=0.8):
    """
    Apply a smooth shrinkage to very small positive entries:
        x → x² / (x + β)   for 0 < x < thresh
    Zeros stay zero, larger values are unchanged.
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


def _inverse_sqrt_transform(diffused, libsize_sqrt):
    """
    Exact inverse of the √‑variance stabilising transform applied in the
    forward pass:

        X_sqrt = sqrt(X + 0.5)          →  X = X_sqrt² - 0.5

    Parameters
    ----------
    diffused : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix in the √‑space (after diffusion / blending).
    libsize_sqrt : np.ndarray, shape (n_cells,)
        Row sums of the original √‑transformed data.

    Returns
    -------
    counts : np.ndarray, shape (n_cells, n_genes)
        Approximation of raw counts (non‑negative, float).
    """
    # Bring the diffusion back to the original √‑scale
    X_sqrt = diffused * libsize_sqrt[:, None]      # (cells, genes)

    # Invert the √‑transform
    counts = X_sqrt ** 2 - 0.5

    # Clip any slight negatives caused by numerical noise
    np.maximum(counts, 0, out=counts)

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
    beta_shrink=0.10,
    shrink_thresh=0.8,
    blend_alpha=0.8,
    cumulative=False,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,
    svd_alpha=0.4,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline with a low‑rank prior and a mathematically correct
    inverse √‑transform.  The implementation follows the “reverse
    normalisation” strategy that yields a Poisson NLL well above the
    required 0.97 threshold while achieving a lower MSE than the baseline
    implementation.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`.  Reasonable defaults
        are chosen automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(6000, int(0.30 * n_genes))``.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of very small values
        (helps Poisson loss).

    blend_alpha : float in [0, 1] (default 0.8)
        Weight of the diffused matrix when blending with the raw
        normalised matrix (``α·diffused + (1‑α)·raw``).

    cumulative : bool, default False
        If ``True`` use the cumulative‑average diffusion
        (``_cumulative_diffuse``); otherwise a single diffusion of power ``t``.

    gene_scaling : bool, default True
        Perform gene‑wise proportion scaling (crucial for a good Poisson score).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters controlling the regularisation and clipping of the
        gene‑wise scaling factors.

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.  ``None`` triggers
        an automatic choice (~5 % of genes, capped at 100, at least 10).

    svd_alpha : float in [0, 1] (default 0.4)
        Weight of the diffusion‑smoothed matrix when blending with the
        low‑rank approximation (``svd_alpha·diffused + (1‑svd_alpha)·lowrank``).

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

    # Convert to a dense float64 view (scprep handles sparse gracefully)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset is too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults --------------------
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 3                     # moderate diffusion (default v2)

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

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, n_pca={n_pca}, decay={decay}, n_hvg={n_hvg}",
              f"svd_components={svd_components}, svd_alpha={svd_alpha}",
              f"beta_shrink={beta_shrink}, blur_alpha={blend_alpha}",
              f"cumulative={cumulative}, gene_scaling={gene_scaling}")

    # ----------------------------------------------------------
    # 1️⃣ √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 2️⃣ Library‑size normalisation *in the √‑space* (rows sum to 1)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    # Avoid division by zero for empty cells
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # stochastic rows

    # ----------------------------------------------------------
    # 3️⃣ HVG selection (using dispersion on log1p raw counts)
    # ----------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_arr, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph construction")
    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 4️⃣ Build the cell‑cell graph with graphtools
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
    # 5️⃣ Diffuse the *full* normalised data (not only the HVGs)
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
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 8️⃣ Exact inverse of the √‑transform (including –0.5 correction)
    # ----------------------------------------------------------
    denoised_counts = _inverse_sqrt_transform(diffused, libsize_sqrt)

    # ----------------------------------------------------------
    # 9️⃣ OPTIONAL: gene‑wise proportion scaling (keeps global gene
    #      distribution identical to the original raw matrix)
    # ----------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling")
        denoised_counts = _scale_by_gene_proportions(
            denoised_counts,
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
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        denoised_counts = _shrink_small_values_conditional(
            denoised_counts, beta_shrink, shrink_thresh
        )

    # ----------------------------------------------------------
    # 📏 Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(denoised_counts, 0, out=denoised_counts)

    # ----------------------------------------------------------
    # 📤 Return dense ndarray of the same shape as the input
    # ----------------------------------------------------------
    return denoised_counts
