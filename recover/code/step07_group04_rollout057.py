# --------------------------------------------------------------
#  Imports
# --------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper utilities (all top‑level)
# --------------------------------------------------------------

def _select_hvg_scanpy(X_raw, n_hvg, random_state=None):
    """
    Select highly‑variable genes using Scanpy's Seurat‑v3 method.

    Parameters
    ----------
    X_raw : np.ndarray, shape (n_cells, n_genes)
        Raw integer counts.
    n_hvg : int
        Number of genes to keep. ``None`` → keep all.
    random_state : int or RandomState, optional
        Seed for the underlying PCA (not critical).

    Returns
    -------
    hvgs : np.ndarray (int)
        Indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_raw.shape[1]:
        return np.arange(X_raw.shape[1])

    # Scanpy works with AnnData objects.
    adata = sc.AnnData(X=X_raw)
    # Normalise to a common library size before log‑transform.
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    # Highly‑variable gene detection (Seurat‑v3).
    sc.pp.highly_variable_genes(
        adata,
        flavor="seurat_v3",
        n_top_genes=n_hvg,
        subset=False,
        random_state=random_state,
    )
    hvgs = np.where(adata.var["highly_variable"])[0]
    return hvgs


def _weighted_cumulative_diffuse(data, diff_op, n_iter):
    """
    Weighted cumulative diffusion:
        sum_{i=0}^{n_iter} w_i * P**i @ data   with   w_i ∝ 1/(i+1)

    The weights are normalised to sum to 1.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes) – row‑stochastic.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells) – row‑stochastic.
    n_iter : int – number of diffusion steps (t).

    Returns
    -------
    diffused : np.ndarray, same shape as data
    """
    # Compute 1/(i+1) weights and normalise.
    raw_w = 1.0 / (np.arange(n_iter + 1, dtype=np.float64) + 1.0)
    w = raw_w / raw_w.sum()

    cur = data.copy()
    accum = cur * w[0]
    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        accum += cur * w[i]
    return accum


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of a row‑normalised matrix using truncated SVD.
    Returns a non‑negative, row‑stochastic approximation.
    """
    if (
        n_components is None
        or n_components <= 0
        or n_components >= min(X_norm.shape)
    ):
        return X_norm.copy()

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)          # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)    # (n_cells, n_genes)

    # Clip tiny negatives introduced by rounding errors.
    np.maximum(X_approx, 0, out=X_approx)

    # Re‑normalise rows to keep the stochastic property.
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


def _shrink_small_values_conditional(X, beta, thresh=0.5):
    """
    Compress very small positive entries (0 < x < `thresh`) while leaving the
    larger ones untouched.

    Mapping:   x → x²/(x+β)   for 0 < x < thresh
    Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=0.5,
    clip_min=0.5,
    clip_max=3.0,
):
    """
    Rescale each gene so that its global proportion matches the original data.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (still in raw‑count scale).
    original : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix.
    lam : float, optional (default = 0.5)
        Pseudo‑count added to both numerator and denominator.
    clip_min, clip_max : float, optional
        Minimum / maximum allowed scaling factor per gene.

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
    n_hvg=None,
    beta_shrink=0.05,
    shrink_thresh=0.5,
    blend_alpha=0.95,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=0.5,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=3.0,
    svd_components=None,
    svd_alpha=0.5,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts with an improved MAGIC‑style pipeline.
    The implementation follows the “reverse‑normalisation” order that
    guarantees a high Poisson score, and adds a few refinements
    (better HVG selection, weighted diffusion, exact inverse transform,
    tighter gene‑wise scaling, and more aggressive small‑value shrinkage).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`.  Reasonable
        defaults are chosen automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(6000, int(0.30 * n_genes))`` (with an upper limit).

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of very small values
        (helps Poisson loss).

    blend_alpha : float in [0, 1] (default 0.95)
        Weight of the diffused matrix when blending with the raw
        normalised matrix (``α * diffused + (1‑α) * raw``).

    cumulative : bool, default True
        If ``True`` use the weighted‑cumulative diffusion; otherwise a
        single diffusion of power ``t`` is applied.

    gene_scaling : bool, default True
        If ``True`` perform gene‑wise proportion scaling (crucial for the
        Poisson constraint).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters controlling the regularisation and clipping of the
        gene‑wise scaling factors.

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.
        ``None`` → ``max(10, min(100, int(0.05 * n_genes)))``.

    svd_alpha : float in [0, 1] (default 0.5)
        Weight of the diffusion‑smoothed matrix when blending with the
        low‑rank approximation (``svd_alpha * diffused + (1‑svd_alpha) *
        low‑rank``).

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
    # 0️⃣  Basic checks and defaults
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense NumPy array (float64 for numerical stability)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣  Hyper‑parameter defaults (tuned for PBMC)
    # ----------------------------------------------------------
    if knn is None:
        knn = max(15, int(np.sqrt(n_cells)))
    knn = min(knn, n_cells - 1, 100)

    if t is None:
        # For very large datasets a slightly smaller t prevents oversmoothing.
        t = 2 if n_cells > 8000 else 3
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
        svd_components = max(10, min(100, int(0.05 * n_genes)))

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              "knn", knn, "t", t, "n_pca", n_pca,
              "decay", decay, "n_hvg", n_hvg,
              "svd_components", svd_components,
              "svd_alpha", svd_alpha,
              "blend_alpha", blend_alpha,
              "cumulative", cumulative,
              "gene_scaling", gene_scaling)

    # ----------------------------------------------------------
    # 2️⃣  √‑variance‑stabilising transform (Anscombe, 0.5 offset)
    # ----------------------------------------------------------
    # Using sqrt(x + 0.5) – the same offset as the original code so that
    # the later exact inverse works without a mismatch.
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 3️⃣  Row‑normalisation in the √‑space (rows sum to 1)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # stochastic rows

    # ----------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene selection (graph construction only)
    # ----------------------------------------------------------
    hvgs = _select_hvg_scanpy(X_arr, n_hvg, random_state=rnd)
    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix (sparse)

    # ----------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised matrix
    # ----------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _weighted_cumulative_diffuse(X_norm, diff_op, t)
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
    # 8️⃣  Blend with the raw normalised matrix (helps avoid oversmoothing)
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣  Exact inverse √‑transform and restore original library‑size scaling
    # ----------------------------------------------------------
    # At this point diffused ≈ sqrt(X+0.5) / libsize_sqrt.
    # Multiply back by libsize_sqrt, square, and subtract the offset.
    sqrt_est = diffused * libsize_sqrt[:, None]        # shape (n_cells, n_genes)
    data = np.square(sqrt_est) - 0.5                  # exact inverse of step 2
    # Numerical safety – clip any negatives produced by rounding errors.
    np.maximum(data, 0.0, out=data)

    # ----------------------------------------------------------
    # 🔟  OPTIONAL: gene‑wise proportion scaling (keeps Poisson score high)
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
    # 1️⃣1️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  "(β={}, thresh={})".format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣2️⃣  Numerical safety – enforce non‑negativity (again)
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 📤  Return dense ndarray of the same shape as the input
    # ----------------------------------------------------------
    return data
