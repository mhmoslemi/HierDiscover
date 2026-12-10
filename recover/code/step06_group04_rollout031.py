# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (still called magic_denoise)
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd

# ----------------------------------------------------------------------
#  Helper utilities – all defined at top level (no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Pick the most variable genes from a row‑normalised matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised (√‑space) data.
    n_hvg : int or None
        Number of HVGs to keep – ``None`` or non‑positive returns all genes.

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
    """One diffusion step (matrix‑vector product)."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute (I + P + … + Pⁿ) / (n+1) @ data  (cumulative averaging).
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _shrink_small_values_conditional(X, beta, thresh=0.75):
    """
    Compress very small positive entries while leaving larger ones untouched.
    Mapping for 0 < x < thresh:  x → x²/(x+β).  Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink very small values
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
    Rescale each gene so that its global proportion matches the original data.
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _pca_reconstruct_hvg(X_norm, hvgs, n_components, random_state):
    """
    Low‑rank reconstruction of the selected HVG block using truncated SVD.
    Returns a non‑negative matrix of shape (n_cells, len(hvgs)).
    """
    if n_components <= 0 or len(hvgs) == 0:
        return np.empty((X_norm.shape[0], 0), dtype=np.float64)

    X_hvg = X_norm[:, hvgs]

    U, S, VT = randomized_svd(
        X_hvg,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer='auto',
    )
    X_rec = U @ np.diag(S) @ VT
    np.maximum(X_rec, 0, out=X_rec)   # enforce non‑negativity
    return X_rec


def _per_gene_blend(diffused, raw, gene_means,
                    low_alpha, high_alpha, quantile=0.4):
    """
    Compute a per‑gene blending weight:
        for genes with mean expression below the chosen quantile → high_alpha
        otherwise → low_alpha.
    Returns the blended matrix.
    """
    # threshold on the gene‑wise mean (row‑normalised space)
    thresh = np.quantile(gene_means, quantile)
    # broadcasting works because alpha_vec shape = (n_genes,)
    alpha_vec = np.where(gene_means < thresh, high_alpha, low_alpha)
    # Clip to [0,1] to be safe
    np.clip(alpha_vec, 0.0, 1.0, out=alpha_vec)
    blended = diffused * alpha_vec + raw * (1.0 - alpha_vec)
    return blended


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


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
    beta_shrink=0.15,
    shrink_thresh=0.75,
    blend_alpha=0.75,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    # new hyper‑parameters -------------------------------------------------
    per_gene_blending=True,          # enable per‑gene blend weights
    per_gene_low_alpha=None,         # if None → use ``blend_alpha``
    per_gene_high_alpha=0.90,        # aggressive smoothing for low‑exp genes
    per_gene_quantile=0.40,          # quantile of gene‑means defining “low’’
    pca_weight=0.20,
    pca_n_components=60,
    # --------------------------------------------------------------------
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline with adaptive per‑gene blending, stronger low‑rank augmentation
    and a more aggressive small‑value shrinkage.  The routine follows the
    *reverse‑normalisation* principle (diffuse in √‑space, then invert).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters passed to ``graphtools.Graph``.  Reasonable defaults are
        chosen automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → ``min(6000, int(0.30 * n_genes))``.

    beta_shrink, shrink_thresh :
        Controls the conditional compression of very small values
        (``_shrink_small_values_conditional``).

    blend_alpha : float ∈ [0,1]
        Global diffusion‑to‑raw weight used when ``per_gene_blending`` is
        disabled.

    cumulative : bool, default True
        ``True`` → use cumulative averaging diffusion; ``False`` → apply the
        diffusion operator exactly ``t`` times.

    gene_scaling, gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters for the gene‑wise proportion rescaling step
        (``_scale_by_gene_proportions``).

    per_gene_blending : bool, default True
        If ``True`` the blend weight is computed per gene from the gene‑wise
        means (see ``_per_gene_blend``).  If ``False`` the uniform global
        ``blend_alpha`` is used.

    per_gene_low_alpha, per_gene_high_alpha, per_gene_quantile :
        Fine‑tune the per‑gene blending.  ``per_gene_low_alpha`` defaults to
        ``blend_alpha``; ``per_gene_high_alpha`` is the weight given to low‑
        expressed genes; ``per_gene_quantile`` determines the cutoff between
        “low’’ and “high’’ expression (default 40‑th percentile).

    pca_weight : float ∈ [0,1]
        Fraction of the low‑rank PCA reconstruction that is blended into the
        final matrix (0 disables PCA augmentation).

    pca_n_components : int, default 60
        Number of singular vectors kept for the truncated SVD.  The actual
        number is capped by the data dimensions.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks, defaults, and conversion to dense float array
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- sensible defaults --------------------------------
    if knn is None:
        knn = max(30, int(0.025 * n_cells))      # a bit denser than before
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 10                                    # deeper diffusion

    if decay is None:
        decay = 0.5                               # slightly slower decay

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(6000, int(0.30 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    # sanity checks for the new parameters
    if per_gene_low_alpha is None:
        per_gene_low_alpha = blend_alpha
    if not (0.0 <= per_gene_low_alpha <= 1.0):
        raise ValueError("per_gene_low_alpha must be in [0,1]")
    if not (0.0 <= per_gene_high_alpha <= 1.0):
        raise ValueError("per_gene_high_alpha must be in [0,1]")

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, decay={decay}, n_hvg={n_hvg}, "
              f"blend_alpha={blend_alpha} (global)")

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising √‑transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in sqrt‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # shape (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  Highly‑variable‑gene selection (graph construction only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for graph")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build k‑NN graph (graphtools takes care of the PCA step)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 5️⃣  Diffusion on the *full* normalised matrix
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Per‑gene blending of diffused vs. raw normalised matrix
    # ------------------------------------------------------------------
    if per_gene_blending:
        # gene‑wise means in the √‑normalised space
        gene_means = X_norm.mean(axis=0)      # shape (n_genes,)
        blended = _per_gene_blend(
            diffused,
            X_norm,
            gene_means,
            low_alpha=per_gene_low_alpha,
            high_alpha=per_gene_high_alpha,
            quantile=per_gene_quantile,
        )
    else:
        blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Optional low‑rank PCA augmentation (applied only on the HVGs)
    # ------------------------------------------------------------------
    if pca_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp = min(pca_n_components, max_possible)
        if n_comp > 0:
            if verbose:
                print("[magic_denoise] PCA augmentation on",
                      hvgs.size, "HVGs with", n_comp, "components")
            pca_rec = _pca_reconstruct_hvg(X_norm, hvgs, n_comp,
                                           random_state=rnd)
            # blend the low‑rank signal back in (only for the HVG columns)
            blended[:, hvgs] = (
                (1.0 - pca_weight) * blended[:, hvgs] + pca_weight * pca_rec
            )
        else:
            if verbose:
                print("[magic_denoise] skipped PCA (n_comp=0)")

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform and restore original per‑cell library size
    # ------------------------------------------------------------------
    data = np.square(blended)                     # (√‑space)² → pseudo‑counts
    data = data * libsize_sqrt[:, None]           # re‑apply per‑cell library scaling

    # ------------------------------------------------------------------
    # 9️⃣  Gene‑wise proportion scaling (keeps the global gene distribution)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small positive entries
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 🔢  Final safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # ✅  Return the denoised matrix (same shape as the input)
    # ------------------------------------------------------------------
    return data
