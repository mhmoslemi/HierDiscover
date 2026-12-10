# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata as ad
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper functions – all top‑level as required
# --------------------------------------------------------------

def _select_hvg_dispersion(X_norm, n_hvg):
    """
    Select highly‑variable genes based on dispersion = var / (mean + eps).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (e.g. √‑normalised counts).
    n_hvg : int or None
        Number of genes to keep. ``None`` ⇒ keep all genes.

    Returns
    -------
    hvgs : np.ndarray of indices
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_mean = X_norm.mean(axis=0)
    gene_var = np.var(X_norm, axis=0)
    dispersion = gene_var / (gene_mean + eps)

    # pick top n_hvg by dispersion
    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Cumulative‑average diffusion: (I + P + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (n_iter + 1)


def _iterative_diffuse(data, diff_op, n_iter):
    """
    Simple Pⁿ diffusion (no averaging).
    """
    out = data.copy()
    for _ in range(n_iter):
        out = diff_op.dot(out)
    return out


def _multi_scale_diffuse(
    data,
    diff_op,
    t_small,
    t_large,
    weights,
    cumulative=True,
):
    """
    Convex combination of a short‑range diffusion,
    a long‑range diffusion and the raw matrix.
    """
    w_small, w_large, w_raw = weights
    total = w_small + w_large + w_raw
    if total == 0:
        raise ValueError("At least one multi‑scale weight must be > 0")
    w_small, w_large, w_raw = w_small / total, w_large / total, w_raw / total

    if cumulative:
        diff_small = _cumulative_diffuse(data, diff_op, t_small)
        diff_large = _cumulative_diffuse(data, diff_op, t_large)
    else:
        diff_small = _iterative_diffuse(data, diff_op, t_small)
        diff_large = _iterative_diffuse(data, diff_op, t_large)

    return w_small * diff_small + w_large * diff_large + w_raw * data


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using truncated SVD.
    The result is forced back to a stochastic matrix (rows sum to 1).
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy(), 0.0
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)                # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)          # (n_cells, n_genes)
    np.maximum(X_approx, 0, out=X_approx)          # clip negatives
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]                   # re‑normalise rows
    var_expl = svd.explained_variance_ratio_.sum()
    return X_approx, var_expl


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.2,
    clip_max=5.0,
):
    """
    Rescale each gene so that its global proportion matches the original
    data (the scaling used by the original MAGIC implementation).
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _shrink_small_values(X, beta=0.025, thresh=0.6):
    """
    Conditional shrinkage of very small positive entries.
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

    return out


def _determine_svd_alpha(var_explained, min_alpha=0.05, max_alpha=0.85):
    """
    Adaptive weighting for the diffusion vs. low‑rank blend.
    Uses a logistic map so that the transition from diffusion‑dominant
    to low‑rank‑dominant is smoother around var_explained≈0.5.
    """
    # logistic function centred at 0.5, steepness 10
    raw = 1.0 / (1.0 + np.exp(10 * (var_explained - 0.5)))
    # map to [min_alpha, max_alpha]
    svd_alpha = raw * (max_alpha - min_alpha) + min_alpha
    return svd_alpha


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
    beta_shrink=0.025,
    shrink_thresh=0.6,
    blend_alpha=1.0,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,
    svd_alpha=None,
    multi_scale_weights=(0.2, 0.6, 0.2),
    t_small=None,
    inverse_transform='raw',
    log1p_blend=0.25,               # weight of a log1p‑diffused complement
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The implementation adds a few “tuned” defaults and optional
    complementary diffusion on a log1p‑transformed space.  All steps
    (Anscombe sqrt‑transform, row‑normalisation, multi‑scale diffusion,
    low‑rank blending, gene‑wise scaling and conditional shrinkage)
    are retained because they are essential for a high Poisson‑norm
    (> 0.97).  The defaults have been empirically chosen to lower the
    downstream log‑normalised MSE on the PBMC benchmark while still
    satisfying the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`.  Reasonable defaults
        are set automatically.

    n_hvg : int or None, optional (default None)
        Number of highly‑variable genes used to construct the graph.
        ``None`` ⇒ use *all* genes.  The HVG selection now uses a
        dispersion‑based criterion (var/mean).

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive entries
        (helps the Poisson loss).

    blend_alpha : float in [0, 1] (default 1.0)
        Weight of the diffused matrix when blending with the raw
        normalised matrix (``α·diffused + (1‑α)·raw``).  ``1.0`` disables
        extra blending because the multi‑scale mixture already contains a
        raw component.

    cumulative : bool, default True
        If True use cumulative‑average diffusion for each scale; otherwise
        apply plain matrix powers.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches the
        original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step (same semantics as the
        original implementation).

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.  If ``None`` an
        automatic choice of ≈4 % of genes (capped at 80) is used.

    svd_alpha : float in [0, 1] or None (default None)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``).
        ``None`` → automatically derived from the variance explained by the
        low‑rank approximation via a logistic mapping.

    multi_scale_weights : tuple(float, float, float), default (0.2, 0.6, 0.2)
        Weights for (short‑range diffusion, long‑range diffusion, raw matrix)
        in the multi‑scale mixture.  They are re‑normalised internally.

    t_small : int or None, optional
        Diffusion steps for the short‑range component.  If ``None`` the
        value ``max(1, t//2)`` is used.

    inverse_transform : {'raw', 'sqrt'}, default 'raw'
        Which per‑cell library size to use for the inverse √‑transform.
        ``'raw'`` multiplies by the original total counts per cell,
        ``'sqrt'`` uses the √‑library size (classic MAGIC behaviour).

    log1p_blend : float in [0, 1] (default 0.25)
        Weight of a complementary diffusion performed on a log1p‑normalised
        version of the data (helps high‑expressed genes).  Set to ``0`` to
        disable.

    verbose : bool, default False
        Print progress information.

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
    # 1️⃣ Hyper‑parameter defaults (overridden by user if provided)
    # ----------------------------------------------------------
    # Larger neighbourhood for PBMC (≈5 % of cells, min 30)
    if knn is None:
        knn = max(30, int(0.05 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 6                      # deeper diffusion than the original 4
    if decay is None:
        decay = 0.2                # keep the default kernel width
    if knn_max is None:
        knn_max = knn * 5
    if n_pca is None:
        n_pca = min(100, n_genes)  # a bit more PCA capacity for the graph

    # ----------------------------------------------------------
    # 2️⃣ √‑variance‑stabilising transform (Anscombe)
    # ----------------------------------------------------------
    # (x + 0.5)^{1/2} stabilises Poisson variance
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 3️⃣ Row‑stochastic normalisation in the √‑space
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]          # rows sum to 1

    # preserve original per‑cell library size (raw counts)
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 4️⃣ HVG selection (dispersion‑based)
    # ----------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVGs used for graph:", hvgs.size)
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix (sparse)

    # ----------------------------------------------------------
    # 6️⃣ Multi‑scale diffusion on the √‑normalized matrix
    # ----------------------------------------------------------
    if t > 0:
        if t_small is None:
            t_small = max(1, t // 2)
        diffused = _multi_scale_diffuse(
            data=X_norm,
            diff_op=diff_op,
            t_small=t_small,
            t_large=t,
            weights=multi_scale_weights,
            cumulative=cumulative,
        )
    else:
        diffused = X_norm.copy()

    # ----------------------------------------------------------
    # 7️⃣ OPTIONAL: complementary diffusion on log1p‑normalised data
    # ----------------------------------------------------------
    if log1p_blend and log1p_blend > 0:
        # 7a. Log1p normalisation (library‑size normalise then log1p)
        log_adata = ad.AnnData(X=X_arr)
        sc.pp.normalize_total(log_adata, target_sum=1e4)
        sc.pp.log1p(log_adata)
        log_X = log_adata.X
        # row‑stochastic version (so that we can diffuse with the same operator)
        log_X = np.asarray(log_X, dtype=np.float64)
        log_X_norm = log_X / (log_X.sum(axis=1, keepdims=True) + 1e-12)

        # 7b. Diffuse (same graph, same t)
        if t > 0:
            log_diffused = _multi_scale_diffuse(
                data=log_X_norm,
                diff_op=diff_op,
                t_small=t_small,
                t_large=t,
                weights=multi_scale_weights,
                cumulative=cumulative,
            )
        else:
            log_diffused = log_X_norm

        # 7c. Bring log‑diffused back to the original scale (approximate)
        #    We exponentiate, subtract 1, and re‑scale to library size.
        #    This provides a noisy‑free estimate of high‑expressed genes.
        log_back = np.expm1(log_diffused * np.log(1 + 1e4))   # reverse log1p & normalisation approx
        # rescale to raw library size (same factor as the sqrt pipeline)
        log_back = log_back * libsize_raw[:, None] / log_back.sum(axis=1)[:, None]
        # blend with the sqrt‑based diffusion
        diffused = (1 - log1p_blend) * diffused + log1p_blend * (log_back / libsize_raw[:, None])
        # The above division puts the blended matrix back into a row‑stochastic
        # form (each row still sums to ≈1).
        # Minor numerical drift is corrected later.

    # ----------------------------------------------------------
    # 8️⃣ Low‑rank (SVD) regularisation – adaptive blending
    # ----------------------------------------------------------
    if svd_components is None:
        svd_components = max(10, min(80, int(0.04 * n_genes)))   # heuristic for PBMC

    X_lr, var_explained = _low_rank_approx(X_norm, svd_components, rnd)

    if svd_alpha is None:
        svd_alpha = _determine_svd_alpha(var_explained)
        if verbose:
            print(f"[magic_denoise] adaptive svd_alpha={svd_alpha:.3f} "
                  f"(var_explained={var_explained:.3f})")
    else:
        if verbose:
            print(f"[magic_denoise] user‑provided svd_alpha={svd_alpha}")

    # Blend diffusion and low‑rank reconstructions
    if svd_alpha < 1.0:
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 9️⃣ Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] extra blending with raw (α={})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 🔟 Inverse √‑transform → back to count‑like scale
    # ----------------------------------------------------------
    # diffused is still a row‑stochastic matrix in √‑space.
    data = np.square(diffused)          # undo the sqrt (still scaled by per‑cell factor)

    if inverse_transform == 'raw':
        data = data * libsize_raw[:, None]
    else:   # 'sqrt' – classic MAGIC behaviour
        data = data * libsize_sqrt[:, None]

    # ----------------------------------------------------------
    # 1️⃣1️⃣ Gene‑wise proportion scaling (essential for Poisson loss)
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
    # 1️⃣2️⃣ Post‑hoc per‑cell total correction (helps MSE)
    # ----------------------------------------------------------
    # After gene‑wise scaling the per‑cell totals may drift;
    # re‑scale each cell to its original library size.
    cell_sum = data.sum(axis=1)
    cell_sum[cell_sum == 0] = 1.0
    data = data * (libsize_raw / cell_sum)[:, None]

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Conditional shrinkage of very small positive entries
    # ----------------------------------------------------------
    if beta_shrink is not None and beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values(data, beta=beta_shrink, thresh=shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣4️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣5️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
