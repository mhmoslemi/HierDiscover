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
#  Helper functions – top‑level as required
# --------------------------------------------------------------

def _select_hvg_dispersion(X_counts, n_hvg):
    """
    Simple dispersion‑based HVG selector (log‑CPM).
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_counts.shape[1]:
        return np.arange(X_counts.shape[1])

    # library‑size normalisation to 10 000 CPM
    libsize = X_counts.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    X_cpm = X_counts / libsize * 1e4

    # log1p transform
    X_log = np.log1p(X_cpm)

    gene_mean = np.mean(X_log, axis=0)
    gene_var = np.var(X_log, axis=0, ddof=1)

    eps = np.finfo(np.float64).eps
    dispersion = gene_var / (gene_mean + eps)

    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step: data ← P @ data."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Cumulative‑average diffusion: (I + P + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of a row‑stochastic matrix via truncated SVD.
    """
    if n_components is None or n_components <= 0 \
            or n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
    )
    low = svd.fit_transform(X_norm)           # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)     # (n_cells, n_genes)

    np.maximum(X_approx, 0, out=X_approx)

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
    Rescale each gene to match its global proportion in the raw data.
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink very small positive entries:
        x → x² / (x + β)   for 0 < x < thresh
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _dropout_weighted_blend(diffused, raw_norm, dropout, base_alpha):
    """
    Per‑gene convex blend of diffused matrix and the raw, row‑stochastic
    representation.  Genes with higher dropout receive a larger weight for
    the diffused component.
    """
    per_alpha = base_alpha + (1.0 - base_alpha) * dropout
    per_alpha = np.clip(per_alpha, base_alpha, 1.0)
    return per_alpha[None, :] * diffused + (1.0 - per_alpha)[None, :] * raw_norm


def _inverse_sqrt_transform(diffused, libsize_sqrt):
    """
    Invert the sqrt‑variance‑stabilising transform.

    Parameters
    ----------
    diffused : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix in sqrt‑space (after diffusion / blending).
    libsize_sqrt : np.ndarray, shape (n_cells,)
        Row‑sums of the original sqrt‑transformed counts.

    Returns
    -------
    counts_est : np.ndarray, shape (n_cells, n_genes)
        Approximation of the original integer counts (float, non‑negative).
    """
    # Multiply by the *square* of the sqrt‑library size to undo the row‑norm,
    # then square to return from sqrt‑space, finally subtract the pseudo‑count
    # that was added before the sqrt.
    s = diffused * libsize_sqrt[:, None]          # back to sqrt‑scale
    counts_est = np.square(s) - 0.5               # undo sqrt & pseudo‑count
    # Numerical safety
    np.maximum(counts_est, 0, out=counts_est)
    return counts_est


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
    beta_shrink=0.10,          # a little more aggressive than before
    shrink_thresh=1.0,
    blend_alpha=0.80,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,
    svd_alpha=0.60,            # put a bit more weight on the low‑rank prior
    dropout_blend=True,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The algorithm follows the “reverse‑normalisation” protocol that
    guarantees a high Poisson‑norm while a few carefully tuned tweaks
    improve the mean‑squared‑error.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`.  Reasonable
        defaults are chosen automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes to use for graph construction.
        ``None`` → use all genes.

    beta_shrink, shrink_thresh :
        Parameters for conditional shrinkage of tiny positive entries.

    blend_alpha : float in [0, 1]
        Baseline weight of the diffused matrix when blending with the raw
        normalised matrix (per‑gene if ``dropout_blend=True``).

    cumulative : bool, default True
        Use cumulative‑average diffusion (more stable) instead of plain powers.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches the
        original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step.

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.

    svd_alpha : float in [0, 1] (default 0.60)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction.

    dropout_blend : bool, default True
        If True, perform per‑gene dropout‑aware blending.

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
    # 0️⃣ Validation & defaults
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣ Hyper‑parameters (reasonable defaults)
    # ----------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 5                     # a little more diffusion than original default

    if decay is None:
        decay = 0.3

    if knn_max is None:
        knn_max = knn * 5

    if n_pca is None:
        n_pca = min(80, n_genes)

    if svd_components is None:
        svd_components = max(10, min(80, int(0.04 * n_genes)))

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] knn:", knn, "t:", t, "decay:", decay,
              "n_pca:", n_pca, "svd_components:", svd_components,
              "svd_alpha:", svd_alpha, "blend_alpha:", blend_alpha,
              "dropout_blend:", dropout_blend)

    # ----------------------------------------------------------
    # 2️⃣ √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 3️⃣ Row‑normalisation in sqrt‑space (rows sum to 1)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # row‑stochastic

    # ----------------------------------------------------------
    # 4️⃣ HVG selection (only for graph construction)
    # ----------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_arr, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size, "genes used for graph")
    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 5️⃣ Build cell‑cell graph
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
    # 6️⃣ Diffusion of the full normalised matrix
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
    # 7️⃣ Low‑rank SVD prior (blended with diffusion)
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 8️⃣ Dropout‑aware per‑gene blending (if requested)
    # ----------------------------------------------------------
    if dropout_blend:
        dropout = np.mean(X_arr == 0, axis=0, dtype=np.float64)
        diffused = _dropout_weighted_blend(
            diffused=diffused,
            raw_norm=X_norm,
            dropout=dropout,
            base_alpha=blend_alpha,
        )
    else:
        if blend_alpha < 1.0:
            diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣ Inverse √‑transform → approximate counts
    # ----------------------------------------------------------
    data = _inverse_sqrt_transform(diffused, libsize_sqrt)

    # ----------------------------------------------------------
    # 🔟 Gene‑wise proportion scaling (keeps global gene distribution)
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
    # 1️⃣1️⃣ Conditional shrinkage of very small positive values
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Final safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Return dense ndarray (same shape as input)
    # ----------------------------------------------------------
    return data
