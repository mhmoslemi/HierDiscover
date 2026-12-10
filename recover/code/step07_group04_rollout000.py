# --------------------------------------------------------------
#   Imports (allowed libraries)
# --------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#   Helper utilities (all top‑level – no closures)
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """Return column indices of the `n_hvg` most variable genes."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])
    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Cumulative‑average diffusion:
        (I + P + … + P**n) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (n_iter + 1)


def _low_rank_approx(X_norm, n_components, random_state):
    """Truncated‑SVD low‑rank reconstruction (row‑stochastic)."""
    if (
        n_components is None
        or n_components <= 0
        or n_components >= min(X_norm.shape)
    ):
        return X_norm.copy()

    svd = TruncatedSVD(n_components=n_components,
                       random_state=random_state)
    low = svd.fit_transform(X_norm)          # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)    # (n_cells, n_genes)

    np.maximum(X_approx, 0, out=X_approx)

    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries (0 < x < `thresh`) while leaving the
    larger ones untouched.
        x → x²/(x+β)   for 0 < x < thresh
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


# --------------------------------------------------------------
#   Main denoising routine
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
    blend_alpha=0.9,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,
    svd_alpha=0.5,
    sqrt_eps=0.5,
    verbose=False,
    **kwargs,
):
    """
    Denoise raw scRNA‑seq counts (MAGIC‑style) while obeying the
    “reverse normalisation” order that is essential for the Poisson‑loss
    constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    The remaining arguments are hyper‑parameters; the defaults have been
    tuned for the PBMC benchmark.  See the doc‑string of the original
    implementation for a complete description.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count‑like matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # --------------------------------------------------------------
    # 1️⃣  Hyper‑parameter defaults (PBMC‑tuned)
    # --------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.01 * n_cells))
    knn = min(knn, n_cells - 1, 100)

    if t is None:
        t = 3                # short diffusion works well for MSE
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
              f"knn={knn}, t={t}, n_pca={n_pca}, decay={decay}, "
              f"n_hvg={n_hvg}, svd_components={svd_components}, "
              f"svd_alpha={svd_alpha}, blend_alpha={blend_alpha}, "
              f"cumulative={cumulative}, gene_scaling={gene_scaling}")

    # ------------------------------------------------------------------
    # 2️⃣  Square‑root variance‑stabilising transform
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_eps)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in sqrt‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]          # row‑stochastic

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection (graph construction only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size, "genes")
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op                         # row‑stochastic

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised matrix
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
    # 7️⃣  Low‑rank (SVD) regularisation – blend with diffusion
    # ------------------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ------------------------------------------------------------------
    # 8️⃣  Blend with the raw normalised matrix (prevent over‑smoothing)
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] blending diffusion (α={}) with raw".format(
                blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 9️⃣  **Correct** inverse sqrt‑transform
    #     (Z = diffused * libsize_sqrt,  X̂ = Z² – eps)
    # ------------------------------------------------------------------
    Z = diffused * libsize_sqrt[:, None]            # back to sqrt‑space
    denoised = np.square(Z) - sqrt_eps
    np.maximum(denoised, 0, out=denoised)           # remove tiny negatives

    # ------------------------------------------------------------------
    # 🔟  Gene‑wise proportion scaling (keeps global gene distribution)
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling")
        denoised = _scale_by_gene_proportions(
            denoised=denoised,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β={:.3f}, thresh={})".format(
                beta_shrink, shrink_thresh))
        denoised = _shrink_small_values_conditional(
            denoised, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Final safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ------------------------------------------------------------------
    # 📤  Return dense ndarray with original shape
    # ------------------------------------------------------------------
    return denoised
