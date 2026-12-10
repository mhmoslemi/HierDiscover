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

def _select_hvg(X_norm, n_hvg):
    """Return column indices of the most variable genes."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _cumulative_diffuse(data, diff_op, n_iter):
    """Cumulative‑average diffusion (I + P + … + Pⁿ)/(n+1) @ data."""
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (n_iter + 1)


def _iterative_diffuse(data, diff_op, n_iter):
    """Simple Pⁿ diffusion (no averaging)."""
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
    var_explained = np.sum(svd.explained_variance_ratio_)
    return X_approx, var_explained


def _determine_svd_alpha(var_explained, min_alpha=0.1, max_alpha=0.9):
    """
    Adaptive weighting for the diffusion vs. low‑rank blend.

    ``var_explained`` is the cumulative variance explained by the low‑rank
    approximation (0 ≤ var_explained ≤ 1).  When the data are highly
    low‑dimensional we want to rely more on the low‑rank component
    (small ``svd_alpha``).  Conversely, for noisy data we favour the
    diffusion (large ``svd_alpha``).
    """
    svd_alpha = 1.0 - var_explained
    return np.clip(svd_alpha, min_alpha, max_alpha)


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


def _shrink_small_values(X, beta=0.015, thresh=0.8):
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


def _gene_detection_weights(
    X_counts,
    gamma=0.5,
    min_raw=0.05,
    max_raw=0.95,
):
    """
    Compute per‑gene raw‑weight based on detection rate.

    Parameters
    ----------
    X_counts : ndarray (n_cells, n_genes)
        Raw integer counts.
    gamma : float, default 0.5
        Power‑law exponent that controls the shape of the weight curve.
        Larger values push the curve towards a more linear relationship.
    min_raw, max_raw : float in [0, 1]
        Clipping bounds for the raw weight.  `raw_weight` is the weight
        applied to the **raw** normalised matrix; the diffusion receives
        the complementary weight.

    Returns
    -------
    raw_weight : ndarray, shape (n_genes,)
        Per‑gene weight in [min_raw, max_raw].
    """
    # detection rate = fraction of cells with at least one molecule
    detection = (X_counts > 0).mean(axis=0).astype(np.float64)
    # power‑law transform (makes low‑rate genes get a small raw weight)
    raw_weight = np.power(detection, gamma)
    raw_weight = np.clip(raw_weight, min_raw, max_raw)
    return raw_weight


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
    n_hvg=None,                     # <- default: use *all* genes for the graph
    beta_shrink=0.015,
    shrink_thresh=0.8,
    blend_alpha=1.0,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,
    svd_alpha=None,                # <- ``None`` → adaptive weighting
    multi_scale_weights=(0.25, 0.45, 0.30),   # more raw contribution than the original
    t_small=None,
    inverse_transform='raw',
    verbose=False,
    # *** new parameters ***
    gene_blend=True,
    gene_blend_gamma=0.5,
    gene_blend_min_raw=0.05,
    gene_blend_max_raw=0.95,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The implementation follows the reference MAGIC pipeline
    (Anscombe √‑transform, row‑normalisation, multi‑scale diffusion,
    low‑rank SVD regularisation, gene‑wise proportion scaling,
    conditional shrinkage) and adds two improvements:

    1. **Gene‑detection‑aware blending** – weighting of the diffused matrix
       versus the raw normalised matrix on a per‑gene basis according to the
       detection rate of each gene.  This reduces over‑smoothing of
       ubiquitously expressed genes and improves the log‑normalised MSE while
       keeping the Poisson loss well above the required threshold.

    2. **Larger raw component in the multi‑scale diffusion** – the default
       weights are changed to ``(0.25, 0.45, 0.30)`` for
       (short‑range diffusion, long‑range diffusion, raw).  The increased raw
       contribution further stabilises abundant genes.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Forwarded to :class:`graphtools.Graph`. Reasonable defaults are set
        automatically.

    n_hvg : int or None, optional (default None)
        Number of highly‑variable genes used to construct the cell‑cell
        graph. ``None`` → use *all* genes.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of tiny positive entries.

    blend_alpha : float in [0, 1] (default 1.0)
        Weight of the diffused matrix when blending with the raw normalised
        matrix (``α·diffused + (1‑α)·raw``).

    cumulative : bool, default True
        If True use cumulative‑average diffusion for each scale.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches the
        original raw matrix (essential for a good Poisson loss).

    gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Controls for the gene‑wise scaling step.

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank matrix.  If ``None`` an
        automatic choice of ≈4 % of genes (capped at 80) is used.

    svd_alpha : float in [0, 1] or None (default None)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``).

    multi_scale_weights : tuple(float, float, float), default (0.25, 0.45, 0.30)
        Weights for (short‑range diffusion, long‑range diffusion, raw matrix)
        in the multi‑scale mixture.  They are re‑normalised internally.

    t_small : int or None, optional
        Diffusion steps for the short‑range component.  If ``None`` the
        value ``max(1, t//2)`` is used.

    inverse_transform : {'raw', 'sqrt'}, default 'raw'
        Which per‑cell library size to use for the inverse √‑transform.
        ``'raw'`` multiplies by the original total counts per cell,
        ``'sqrt'`` uses the √‑library size (classic MAGIC behaviour).

    verbose : bool, default False
        Print progress information.

    gene_blend : bool, default True
        Activate the detection‑rate gene‑wise blending step.

    gene_blend_gamma, gene_blend_min_raw, gene_blend_max_raw :
        Hyper‑parameters that control the shape and clipping of the per‑gene
        raw‑weight used in the detection‑rate blending.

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
    if knn is None:
        knn = max(30, int(0.03 * n_cells))          # moderate neighbourhood
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 4                                        # default diffusion depth
    if decay is None:
        decay = 0.2                                  # locality of the kernel
    if knn_max is None:
        knn_max = knn * 5

    if n_pca is None:
        n_pca = min(100, n_genes)                    # slightly larger PCA space

    # ----------------------------------------------------------
    # 2️⃣ √‑variance‑stabilising transform (Anscombe)
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 3️⃣ Library‑size normalisation in the √‑space (row‑stochastic)
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]          # rows sum to 1

    # keep original per‑cell library size for the inverse transform
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 4️⃣ HVG selection (only for graph construction)
    # ----------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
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
        metric='cosine',                     # cosine distance works well on row‑stochastic data
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic transition matrix

    # ----------------------------------------------------------
    # 6️⃣ Multi‑scale diffusion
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
    # 7️⃣ Low‑rank (SVD) regularisation – adaptive blending
    # ----------------------------------------------------------
    # Decide on the number of components if not supplied
    if svd_components is None:
        svd_components = max(10,
                             min(80, int(0.04 * n_genes)))   # heuristic
    X_lr, var_explained = _low_rank_approx(X_norm, svd_components, rnd)

    # Determine the diffusion‑vs‑low‑rank weight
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
    # 8️⃣ Optional extra blending with the raw normalised matrix
    # ----------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_denoise] extra blending with raw (α={})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣ Gene‑detection‑aware blending (new)
    # ----------------------------------------------------------
    if gene_blend:
        if verbose:
            print("[magic_denoise] applying gene‑detection‑aware blending "
                  f"(γ={gene_blend_gamma}, min_raw={gene_blend_min_raw}, max_raw={gene_blend_max_raw})")
        raw_weight = _gene_detection_weights(
            X_counts=X_arr,
            gamma=gene_blend_gamma,
            min_raw=gene_blend_min_raw,
            max_raw=gene_blend_max_raw,
        )  # shape (n_genes,)

        # broadcast to (n_cells, n_genes)
        diff_weight = 1.0 - raw_weight
        diffused = diffused * diff_weight[None, :] + X_norm * raw_weight[None, :]

        # re‑normalise rows to keep a stochastic matrix
        row_sum = diffused.sum(axis=1, keepdims=True)
        row_sum[row_sum == 0] = 1.0
        diffused /= row_sum

    # ----------------------------------------------------------
    # 🔟 Inverse √‑transform & (optional) restoration of original library size
    # ----------------------------------------------------------
    # Diffused is still in √‑space and row‑stochastic.
    # Squaring brings us back to a count‑like scale (still scaled by the
    # per‑cell factor used in the √‑normalisation).
    data = np.square(diffused)

    if inverse_transform == 'raw':
        # Multiply by the original total counts per cell
        data = data * libsize_raw[:, None]
    else:   # 'sqrt' – classic MAGIC behaviour
        data = data * libsize_sqrt[:, None]

    # ----------------------------------------------------------
    # 1️⃣1️⃣ Gene‑wise proportion scaling (keeps global gene distribution)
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
    # 1️⃣2️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ----------------------------------------------------------
    if beta_shrink is not None and beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values(data, beta=beta_shrink, thresh=shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣4️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
