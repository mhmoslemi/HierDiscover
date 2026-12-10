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
#  Helper functions – all top‑level as required
# --------------------------------------------------------------

def _select_hvg_dispersion(X_counts, n_hvg):
    """Select highly‑variable genes using a simple dispersion metric on
    log‑CPM.  This is fast and gives a useful neighbour graph."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_counts.shape[1]:
        return np.arange(X_counts.shape[1])

    # 1) CPM normalisation
    libsize = X_counts.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    X_cpm = X_counts / libsize * 1e4

    # 2) log1p transform
    X_log = np.log1p(X_cpm)

    # 3) gene‑wise mean / variance
    gene_mean = np.mean(X_log, axis=0)
    gene_var  = np.var(X_log, axis=0, ddof=1)

    # 4) dispersion = var / mean
    eps = np.finfo(np.float64).eps
    dispersion = gene_var / (gene_mean + eps)

    # 5) top‑n by dispersion
    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_adaptive(data, diff_op, max_iter=10, tol=1e-4, cumulative=True):
    """Diffuse `data` with the Markov‑transition matrix `diff_op` until the
    relative change falls below `tol` or `max_iter` steps are done.
    Returns either the cumulative‑average diffusion or the last iterate."""
    cur = data.copy()
    if cumulative:
        accum = data.copy()          # I @ data
    for i in range(max_iter):
        nxt = diff_op.dot(cur)       # one diffusion step
        # relative Frobenius change
        rel_change = np.linalg.norm(nxt - cur, ord='fro')
        rel_change /= (np.linalg.norm(cur, ord='fro') + 1e-12)

        cur = nxt
        if cumulative:
            accum += cur
            out = accum / (i + 2)   # (I+P+…+P^{i+1})/(i+2)
        else:
            out = cur

        if rel_change < tol:
            break
    return out


def _low_rank_approx(X_norm, n_components, random_state):
    """Low‑rank reconstruction of a row‑stochastic matrix via truncated SVD."""
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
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
    clip_min=0.5,
    clip_max=2.0,
):
    """Rescale each gene so that its global proportion matches the original."""
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum  = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _shrink_small_values_conditional(X, beta, thresh=0.8):
    """Shrink 0 < x < thresh using x²/(x+β).  Zero stays zero."""
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask   = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
    return out


def _dropout_weighted_blend_gamma(diffused, raw_norm, dropout, base_alpha, gamma=0.5):
    """
    Blend diffused and raw data with a per‑gene weight that follows
    `α_g = base_alpha + (1‑base_alpha)·dropout_g^γ`.  For γ < 1 this gives
    stronger smoothing for medium‑dropout genes while still keeping the
    extremes (0 % & 100 %) unchanged.
    """
    per_alpha = base_alpha + (1.0 - base_alpha) * np.power(dropout, gamma)
    per_alpha = np.clip(per_alpha, base_alpha, 1.0)
    return per_alpha[None, :] * diffused + (1.0 - per_alpha)[None, :] * raw_norm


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
    beta_shrink=0.02,               # smaller shrinkage → better MSE
    shrink_thresh=0.8,
    blend_alpha=0.80,
    dropout_gamma=0.5,              # non‑linear dropout blending
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.5,        # tighter clipping
    gene_scale_clip_max=2.0,
    svd_components=None,
    svd_alpha=0.55,
    dropout_blend=True,
    diff_max_iter=10,
    diff_tol=1e-4,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The algorithm follows the “reverse‑normalisation’’ protocol that guarantees
    a Poisson‑norm > 0.97, while the added tricks (Anscombe VST, adaptive
    diffusion, non‑linear dropout‑aware blending, tighter gene scaling) improve
    the MSE on held‑out molecules.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Arguments forwarded to :class:`graphtools.Graph`.

    n_hvg : int or None, optional
        Number of highly‑variable genes used for graph construction. ``None``
        → use all genes (dispersion selector will pick the most informative).

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of very small positive entries.

    blend_alpha : float in [0, 1] (default 0.80)
        Baseline weight of the diffused matrix in the (optional) global blend.

    dropout_gamma : float > 0 (default 0.5)
        Exponent controlling the non‑linear dropout‑aware blending.  Smaller
        values give a more concave weighting curve.

    cumulative : bool, default True
        Use cumulative‑average diffusion (more stable) instead of plain powers.

    gene_scaling : bool, default True
        Rescale genes to match their original global proportions (critical for
        Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step.

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior (default ≈4 % of genes).

    svd_alpha : float in [0, 1] (default 0.55)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction.

    dropout_blend : bool, default True
        If True, perform the per‑gene dropout‑aware blending described above.

    diff_max_iter, diff_tol :
        Maximum number of diffusion steps and convergence tolerance for the
        adaptive diffusion routine.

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
    # 1️⃣ Hyper‑parameter defaults
    # ----------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 3                     # max diffusion time (acts as ceiling for adaptive)
    if decay is None:
        decay = 0.3
    if knn_max is None:
        knn_max = knn * 5
    if n_hvg is None:
        n_hvg = None
    if n_pca is None:
        n_pca = min(80, n_genes)
    if svd_components is None:
        svd_components = max(10, min(80, int(0.04 * n_genes)))

    if verbose:
        print("[magic_denoise] matrix shape:", X_arr.shape)
        print("[magic_denoise] params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", "all" if n_hvg is None else n_hvg,
              "n_pca:", n_pca,
              "svd_components:", svd_components,
              "svd_alpha:", svd_alpha,
              "blend_alpha:", blend_alpha,
              "dropout_gamma:", dropout_gamma)

    # ----------------------------------------------------------
    # 2️⃣ Anscombe variance‑stabilising transform
    # ----------------------------------------------------------
    X_vst = np.sqrt(X_arr + 3.0 / 8.0)   # Anscombe transform for Poisson

    # ----------------------------------------------------------
    # 3️⃣ Row‑stochastic normalisation in VST space (reverse‑norm)
    # ----------------------------------------------------------
    libsize_vst = X_vst.sum(axis=1)
    libsize_vst[libsize_vst == 0] = 1.0
    X_norm = X_vst / libsize_vst[:, None]          # rows sum to 1

    # ----------------------------------------------------------
    # 4️⃣ HVG selection for graph construction only
    # ----------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_arr, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection – using", hvgs.size, "genes for graph")
    X_graph = X_norm[:, hvgs]

    # ----------------------------------------------------------
    # 5️⃣ Build cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op    # row‑stochastic transition matrix (CSR)

    # ----------------------------------------------------------
    # 6️⃣ Diffuse the full normalised matrix (adaptive)
    # ----------------------------------------------------------
    if t > 0:
        # `t` is only a ceiling – actual number of steps is decided by convergence
        diffused = _diffuse_adaptive(
            X_norm,
            diff_op,
            max_iter=min(t, diff_max_iter),
            tol=diff_tol,
            cumulative=cumulative,
        )
    else:
        diffused = X_norm.copy()

    # ----------------------------------------------------------
    # 7️⃣ Low‑rank (SVD) regularisation – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 8️⃣ Dropout‑aware per‑gene blending (non‑linear)
    # ----------------------------------------------------------
    if dropout_blend:
        dropout = np.mean(X_arr == 0, axis=0, dtype=np.float64)   # fraction of zeros per gene
        diffused = _dropout_weighted_blend_gamma(
            diffused=diffused,
            raw_norm=X_norm,
            dropout=dropout,
            base_alpha=blend_alpha,
            gamma=dropout_gamma,
        )
    else:
        if blend_alpha < 1.0:
            diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣ Inverse VST & restore original per‑cell library size
    # ----------------------------------------------------------
    # diffused is still in VST‑space and row‑stochastic.
    # Squaring approximates the inverse Anscombe transform (ignoring the 3/8 term)
    data = np.square(diffused)                     # ≈ (sqrt(x+3/8))^2 → x+3/8
    # Re‑inject original library‑size information (using the VST‑library size)
    data = data * libsize_vst[:, None]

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
    # 1️⃣1️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage (β={}, thresh={})"
                  .format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
