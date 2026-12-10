# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (new version)
# --------------------------------------------------------------
# Required imports
import warnings
import time
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD, NMF

# --------------------------------------------------------------
#  Helper functions (all top‑level, as required)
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
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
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
                               clip_min=0.1,
                               clip_max=10.0):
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


def _low_rank_approx_svd(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of a row‑normalised matrix using truncated SVD.

    The result is re‑normalised to have rows sum to one.
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)            # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)      # (n_cells, n_genes)

    np.maximum(X_approx, 0, out=X_approx)      # clip tiny negatives

    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


def _low_rank_approx_nmf(X_norm, n_components, random_state, max_iter=200):
    """
    Low‑rank reconstruction of a row‑normalised matrix using NMF.

    The result is re‑normalised to have rows sum to one.
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()

    model = NMF(
        n_components=n_components,
        init='nndsvda',
        random_state=random_state,
        max_iter=max_iter,
        tol=1e-4,
        alpha=0.0,
        l1_ratio=0.0,
    )
    # NMF expects non‑negative input – X_norm already satisfies this
    W = model.fit_transform(X_norm)
    X_approx = np.dot(W, model.components_)

    np.maximum(X_approx, 0, out=X_approx)

    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


# --------------------------------------------------------------
#  Main denoising routine (improved)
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
    blend_alpha=0.95,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.1,
    gene_scale_clip_max=10.0,
    svd_components=None,
    svd_alpha=0.6,
    use_nmf=False,
    nmf_max_iter=150,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline that includes an optional NMF low‑rank prior and a more
    aggressive HVG/PC selection.

    The algorithm follows the “reverse normalisation” recipe that is
    essential for a high Poisson‑normalised score, then adds several
    refinements that improve the mean‑squared error on log‑normalised
    data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`. Reasonable defaults
        are chosen automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(8000, int(0.40 * n_genes))``.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of very small values
        (helps Poisson loss).

    blend_alpha : float in [0, 1] (default 0.95)
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).

    cumulative : bool, default True
        If ``True`` use the cumulative‑average diffusion; otherwise a single
        diffusion of power ``t`` is applied.

    gene_scaling : bool, default True
        Perform gene‑wise proportion scaling (crucial for low Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters controlling the regularisation and clipping of the gene‑wise
        scaling factors.

    svd_components : int or None, optional
        Number of components for the low‑rank prior (SVD or NMF).  ``None``
        triggers an automatic choice (~3 % of genes, capped at 150).

    svd_alpha : float in [0, 1] (default 0.6)
        Weight of the diffusion‑smoothed matrix when blending with the
        low‑rank approximation (``svd_alpha * diffused + (1‑svd_alpha) *
        low‑rank``).

    use_nmf : bool, default False
        If True, the low‑rank prior is obtained with NMF instead of SVD.
        NMF keeps the reconstruction non‑negative.

    nmf_max_iter : int, default 150
        Maximum number of iterations for the NMF factorisation.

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
    # 0️⃣  Basic checks and defaults
    # ----------------------------------------------------------
    start_time = time.time()
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset is too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults --------------------
    # knn – at least 15 neighbours, otherwise ~3 % of cells
    if knn is None:
        knn = max(15, int(0.03 * n_cells))
    knn = min(knn, n_cells - 1)

    # diffusion time (default slightly lower than the original 6)
    if t is None:
        t = 5

    if decay is None:
        decay = 0.4

    if knn_max is None:
        knn_max = knn * 5

    # number of HVGs for graph construction
    if n_hvg is None:
        n_hvg = min(8000, int(0.40 * n_genes))

    # PCA dimension for graph building
    if n_pca is None:
        n_pca = min(80, n_hvg)

    # low‑rank component count (≈ 3 % of genes, capped at 150, min 10)
    if svd_components is None:
        svd_components = max(10, min(150, int(0.03 * n_genes)))

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              "knn:", knn,
              "t:", t,
              "n_pca:", n_pca,
              "decay:", decay,
              "n_hvg:", n_hvg,
              "svd_components:", svd_components,
              "use_nmf:", use_nmf,
              "svd_alpha:", svd_alpha,
              "blend_alpha:", blend_alpha,
              "beta_shrink:", beta_shrink,
              "shrink_thresh:", shrink_thresh,
              "cumulative:", cumulative,
              "gene_scaling:", gene_scaling)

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
    # 6️⃣  Low‑rank regularisation – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        low_rank = None
        # Try to compute the low‑rank approximation. If NMF is selected,
        # we guard against excessive runtime.
        try:
            if use_nmf:
                # Give NMF a time budget of roughly 30 % of the total budget
                nmf_budget = max(5.0, (400 - (time.time() - start_time)) * 0.3)
                nmf_start = time.time()
                low_rank = _low_rank_approx_nmf(
                    X_norm,
                    n_components=svd_components,
                    random_state=rnd,
                    max_iter=nmf_max_iter,
                )
                if time.time() - nmf_start > nmf_budget:
                    if verbose:
                        print("[magic_denoise] NMF exceeded time budget → fallback to SVD")
                    low_rank = None
            if low_rank is None:
                low_rank = _low_rank_approx_svd(X_norm, svd_components, rnd)
        except Exception as e:
            if verbose:
                print("[magic_denoise] low‑rank prior failed (", e,
                      "). Continuing without it.")
            low_rank = X_norm.copy()

        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * low_rank

    # ----------------------------------------------------------
    # 7️⃣  Blend with the raw normalised matrix (helps avoid oversmoothing)
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffused (α={}) with raw".format(
                blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 8️⃣  Inverse √‑transform and restore original library‑size scaling
    # ----------------------------------------------------------
    # diffused is still in √‑space and row‑stochastic.
    data = np.square(diffused)                 # → count‑scale (still scaled by sqrt libsize)
    data = data * libsize_sqrt[:, None]        # restore per‑cell library‑size information

    # ----------------------------------------------------------
    # 9️⃣  OPTIONAL: gene‑wise proportion scaling (keeps Poisson loss low)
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

    if verbose:
        elapsed = time.time() - start_time
        print("[magic_denoise] finished in {:.2f}s".format(elapsed))

    # ----------------------------------------------------------
    # 📤  Return dense ndarray of the same shape as the input
    # ----------------------------------------------------------
    return data
