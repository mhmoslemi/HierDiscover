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
#  Helper functions (must be top‑level)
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
    # np.argpartition for speed – returns unsorted top‑n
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


def _diffuse_until_converge(data, diff_op, max_iter=10, tol=1e-5, cumulative=True):
    """
    Diffuse data iteratively until the mean absolute change falls below ``tol``.
    If ``cumulative`` is True the cumulative‑average diffusion (as in
    MAGIC) is returned; otherwise the final power‑t diffusion is returned.
    """
    cur = data
    if cumulative:
        accum = data.copy()
    for i in range(max_iter):
        nxt = _diffuse_once(cur, diff_op)
        if cumulative:
            accum += nxt
            out = accum / (i + 2)
        else:
            out = nxt
        # convergence check on the raw matrix (not cumulative average)
        change = np.mean(np.abs(nxt - cur))
        if change < tol:
            return out
        cur = nxt
    return out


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


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Compute a low‑rank reconstruction of a row‑normalised matrix using
    truncated SVD and re‑normalise rows to sum to one.
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)
    X_approx = svd.inverse_transform(low)

    np.maximum(X_approx, 0, out=X_approx)

    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


def _scale_by_gene_proportions_dropout(
    denoised,
    original,
    gamma=0.3,
    lam=1.0,
    clip_min=0.2,
    clip_max=5.0,
):
    """
    Rescale genes to approximately match the original proportions while
    down‑weighting genes that are largely dropout.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised count‑like matrix (still in raw‑count scale).
    original : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix.
    gamma : float, default 0.3
        Strength of the dropout penalty.  Genes with high dropout (many
        zeros) receive a multiplicative factor (1 − γ·dropout_rate).
    lam : float, default 1.0
        Pseudo‑count added to numerator/denominator to avoid division by zero.
    clip_min, clip_max : float, default 0.2 / 5.0
        Limits for the final scaling factor per gene.

    Returns
    -------
    denoised : np.ndarray
        Rescaled version (modified in‑place and also returned).
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    # dropout rate per gene (fraction of zeros)
    dropout = (original == 0).mean(axis=0)

    # classic proportion‑matching factor
    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)

    # apply dropout penalty
    dropout_factor = np.clip(1.0 - gamma * dropout, 0.1, 1.0)
    scale *= dropout_factor

    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _scale_by_cell_library(denoised, original):
    """
    Force each cell’s total count back to its original library size.
    This is performed *after* gene‑wise scaling; it only rescales whole
    rows uniformly.
    """
    cell_orig = original.sum(axis=1).astype(np.float64)
    cell_den = denoised.sum(axis=1).astype(np.float64)

    # avoid division by zero for empty rows
    scale = np.ones_like(cell_orig)
    mask = cell_den > 0
    scale[mask] = cell_orig[mask] / cell_den[mask]

    denoised[mask] *= scale[mask][:, None]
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
    beta_shrink=0.08,
    shrink_thresh=0.5,
    blend_alpha=0.85,
    cumulative=True,
    gene_scaling=True,
    gene_scal_gamma=0.30,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,
    svd_alpha=0.30,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline.

    The function respects the *reversed normalisation* order that is
    essential for a high Poisson score and adds several refinements:

    * adaptive diffusion stopping criterion,
    * stronger low‑rank (SVD) regularisation,
    * dropout‑aware gene‑wise scaling,
    * final per‑cell library‑size correction,
    * optional blending with the raw normalised matrix.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are
        chosen automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(6000, int(0.30 * n_genes))``.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of very small values.

    blend_alpha : float in [0, 1] (default 0.85)
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α * diffused + (1‑α) * raw``).

    cumulative : bool, default True
        If ``True`` use the cumulative‑average diffusion; otherwise a
        plain power‑t diffusion.

    gene_scaling : bool, default True
        Whether to perform dropout‑aware gene‑wise proportion scaling.

    gene_scal_gamma : float, default 0.30
        Strength of the dropout penalty applied during gene scaling.

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior. ``None`` → 5 % of
        genes (capped at 100, minimum 10).

    svd_alpha : float in [0, 1] (default 0.30)
        Weight of the diffused matrix when blending with the low‑rank
        SVD approximation (``svd_alpha * diffused + (1‑svd_alpha) *
        low‑rank``).

    verbose : bool, default ``False``
        If set, prints progress information.

    **kwargs
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------
    # 0️⃣ Basic checks & defaults
    # ------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults -------------------
    if knn is None:
        knn = max(15, int(0.01 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        # ``t`` = None => adaptive diffusion; otherwise use the supplied int
        t = None

    if decay is None:
        decay = 0.4

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(6000, int(0.30 * n_genes))

    if n_pca is None:
        n_pca = min(50, n_hvg)

    if svd_components is None:
        svd_components = max(10, min(100, int(0.05 * n_genes)))

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, n_pca={n_pca}, decay={decay}, n_hvg={n_hvg}",
              f"svd_components={svd_components}, svd_alpha={svd_alpha}",
              f"blend_alpha={blend_alpha}, cumulative={cumulative}")

    # ------------------------------------------------------
    # 1️⃣ √‑variance‑stabilising transform
    # ------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------
    # 2️⃣ Library‑size normalisation *in √‑space* (rows sum to 1)
    # ------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # stochastic rows

    # ------------------------------------------------------
    # 3️⃣ HVG selection (graph only)
    # ------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------
    # 4️⃣ Build the cell‑cell graph (graphtools)
    # ------------------------------------------------------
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix

    # ------------------------------------------------------
    # 5️⃣ Diffusion (adaptive or fixed)
    # ------------------------------------------------------
    if t is None:
        # adaptive diffusion – stop when change < 1e‑5 or after 10 steps
        diffused = _diffuse_until_converge(X_norm, diff_op,
                                           max_iter=10, tol=1e-5,
                                           cumulative=cumulative)
        if verbose:
            print("[magic_denoise] adaptive diffusion finished")
    else:
        # fixed‑t diffusion (as in original MAGIC)
        if cumulative:
            diffused = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)

    # ------------------------------------------------------
    # 6️⃣ Low‑rank (SVD) regularisation – blend with diffusion
    # ------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr
        if verbose:
            print("[magic_denoise] blended low‑rank (svd_alpha="
                  f"{svd_alpha})")

    # ------------------------------------------------------
    # 7️⃣ Blend with the raw normalised matrix (helps avoid oversmoothing)
    # ------------------------------------------------------
    if blend_alpha < 1.0:
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm
        if verbose:
            print("[magic_denoise] blended with raw (blend_alpha="
                  f"{blend_alpha})")

    # ------------------------------------------------------
    # 8️⃣ Inverse √‑transform & restore per‑cell library size (still in raw scale)
    # ------------------------------------------------------
    data = np.square(diffused)                     # back to count‑scale (≈X+0.5)
    data = data * libsize_sqrt[:, None]            # re‑attach original libsize (sqrt)

    # ------------------------------------------------------
    # 9️⃣ Gene‑wise proportion scaling (drop‑out aware)
    # ------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] dropout‑aware gene scaling (γ={})"
                  .format(gene_scal_gamma))
        data = _scale_by_gene_proportions_dropout(
                denoised=data,
                original=X_arr,
                gamma=gene_scal_gamma,
                lam=gene_scal_lambda,
                clip_min=gene_scale_clip_min,
                clip_max=gene_scale_clip_max,
        )

    # ------------------------------------------------------
    # 🔟 Final per‑cell library‑size correction
    # ------------------------------------------------------
    if verbose:
        print("[magic_denoise] final per‑cell library‑size correction")
    data = _scale_by_cell_library(data, X_arr)

    # ------------------------------------------------------
    # 1️⃣1️⃣ Conditional shrinkage of very small values
    # ------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] conditional shrinkage (β={}, thresh={})"
                  .format(beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink,
                                                shrink_thresh)

    # ------------------------------------------------------
    # 1️⃣2️⃣ Numerical safety – enforce non‑negativity
    # ------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------
    # 📤 Return denoised matrix (same shape as input)
    # ------------------------------------------------------
    return data
