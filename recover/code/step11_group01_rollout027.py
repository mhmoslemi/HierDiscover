# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import scipy.sparse as sp
from sklearn.metrics import mean_squared_error
# --------------------------------------------------------------
#  Helper functions – all top‑level as required
# --------------------------------------------------------------

def _select_hvg(X_norm, n_hvg):
    """Select the most variable genes (by variance) from a row‑stochastic matrix."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])
    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _cumulative_diffuse(data, diff_op, n_iter):
    """Cumulative‑average diffusion: (I + P + … + Pⁿ)/(n+1) @ data."""
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (n_iter + 1)


def _iterative_diffuse(data, diff_op, n_iter):
    """Apply Pⁿ to data (no averaging)."""
    out = data.copy()
    for _ in range(n_iter):
        out = diff_op.dot(out)
    return out


def _multi_scale_diffuse_general(
    data,
    diff_op,
    t_vals,
    w_vals,
    raw_weight=0.0,
    cumulative=True,
):
    """
    Weighted multi‑scale diffusion. ``data`` must be row‑stochastic.
    """
    if len(t_vals) != len(w_vals):
        raise ValueError("t_vals and w_vals must have the same length")
    total_w = raw_weight + sum(w_vals)
    if total_w == 0:
        raise ValueError("At least one diffusion weight must be > 0")
    out = raw_weight * data
    for t, w in zip(t_vals, w_vals):
        if w == 0:
            continue
        part = _cumulative_diffuse(data, diff_op, t) if cumulative else _iterative_diffuse(data, diff_op, t)
        out += w * part
    return out / total_w


def _low_rank_approx(X_norm, n_components, random_state):
    """Low‑rank reconstruction of a row‑stochastic matrix via truncated SVD."""
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)           # (cells, n_components)
    X_approx = svd.inverse_transform(low)     # (cells, genes)
    np.maximum(X_approx, 0, out=X_approx)
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]
    return X_approx


def _scale_by_gene_proportions(denoised, original, lam=1.0, clip_min=0.5, clip_max=2.0):
    """
    Rescale each gene so its global proportion matches the original data.
    This step is required for a good Poisson loss.
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)
    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)
    denoised *= scale
    return denoised


def _shrink_small_values(X, beta=0.025, thresh=0.7):
    """Conditional shrinkage of tiny positive entries (0 < x < thresh)."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    out = np.zeros_like(X, dtype=np.float64)
    # shrink the small values: x → x²/(x+β)
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)
    # keep larger positives unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
    return out


def _post_low_rank_denoise(denoised, n_components, alpha, random_state):
    """
    Second‑stage low‑rank smoothing applied after ensemble averaging.
    ``alpha`` = weight of low‑rank reconstruction (0 = keep original).
    """
    if alpha <= 0:
        return denoised
    row_sum = denoised.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_norm = denoised / row_sum[:, None]
    low = _low_rank_approx(X_norm, n_components, random_state)
    low_counts = low * row_sum[:, None]
    out = alpha * low_counts + (1.0 - alpha) * denoised
    return out


def _denoise_once_inner(
    X_norm,
    libsize_raw,
    libsize_sqrt,
    hvgs,
    knn,
    t,
    n_pca,
    decay,
    knn_max,
    random_state,
    n_jobs,
    t_vals,
    w_vals,
    raw_weight,
    cumulative,
    svd_components,
    svd_alpha,
    blend_alpha,
    inverse_transform,
):
    """
    Perform a single diffusion/LR pass.
    Returns a *count‑like* matrix (still needs gene‑wise scaling & shrinkage).
    """
    # ---- 1️⃣ Build graph on selected HVGs ----
    X_graph = X_norm[:, hvgs]
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic

    # ---- 2️⃣ Multi‑scale diffusion ----
    if t_vals or raw_weight:
        diffused = _multi_scale_diffuse_general(
            data=X_norm,
            diff_op=diff_op,
            t_vals=t_vals,
            w_vals=w_vals,
            raw_weight=raw_weight,
            cumulative=cumulative,
        )
    else:
        diffused = X_norm.copy()

    # ---- 3️⃣ Low‑rank SVD regularisation before diffusion ----
    if svd_alpha < 1.0:
        if svd_components is None:
            svd_components = max(10, min(80, int(0.04 * X_norm.shape[1])))
        X_lr = _low_rank_approx(X_norm, svd_components, random_state)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ---- 4️⃣ Optional blending with raw normalised matrix ----
    if blend_alpha < 1.0:
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ---- 5️⃣ Inverse √‑transform (recover a count‑like matrix) ----
    data = np.square(diffused)          # rows still sum to 1 after squaring
    if inverse_transform == 'raw':
        data = data * libsize_raw[:, None]
    else:   # 'sqrt'
        data = data * libsize_sqrt[:, None]

    return data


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
    n_hvg=2000,
    beta_shrink=0.025,
    shrink_thresh=0.7,
    blend_alpha=0.9,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=2.0,
    svd_components=None,
    svd_alpha=0.4,
    multi_scale_weights=(0.12, 0.28, 0.6, 0.0),   # (small, mid, large, raw)
    t_small=None,
    t_mid=None,
    n_ensembles=8,
    knn_variation=0.2,
    t_variation=1,                # integer jitter applied to t per ensemble
    post_svd_alpha=0.75,
    post_svd_components=None,
    inverse_transform='raw',
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser.

    The core modifications compared with the reference implementation are:
      • larger ensemble (default 8) with randomised HVG subsets, knn and diffusion time,
      • stronger emphasis on the long‑range diffusion scale,
      • tighter gene‑wise scaling (clip [0.5, 2.0]),
      • more aggressive small‑value shrinkage,
      • a second low‑rank smoothing step after the ensemble,
      • a modestly larger default ``knn`` (≈ 4 % of cells) and more PCA components.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    All other parameters are identical to those in the original reference
    implementation, but default values have been tuned for lower MSE while
    keeping the Poisson constraint satisfied.
    """
    # ----------------------------------------------------------
    # 0️⃣ Basic validation & deterministic handling
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣ Hyper‑parameter defaults (data‑driven)
    # ----------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.04 * n_cells))   # a bit larger than the original 0.03
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 6                               # larger diffusion time than default 4

    if decay is None:
        decay = 0.2

    if knn_max is None:
        knn_max = knn * 5

    if n_pca is None:
        n_pca = min(100, max(30, n_genes // 5))

    # ----------------------------------------------------------
    # 2️⃣ √‑variance‑stabilising transform + library normalisation
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # rows sum to 1 (stochastic)

    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 3️⃣ HVG pool for the ensemble
    # ----------------------------------------------------------
    if n_hvg is None or n_hvg >= n_genes:
        hvg_pool = np.arange(n_genes)
    else:
        pool_size = min(
            n_genes,
            max(n_hvg * 2, n_hvg + 10)
        )
        hvg_pool = _select_hvg(X_norm, pool_size)

    # ----------------------------------------------------------
    # 4️⃣ Diffusion schedule & multi‑scale weights
    # ----------------------------------------------------------
    if t_small is None:
        t_small = max(1, t // 3)
    if t_mid is None:
        t_mid_val = max(1, t // 2)
    else:
        t_mid_val = t_mid

    # parse multi‑scale weights (accept 3‑ or 4‑tuple)
    if isinstance(multi_scale_weights, (list, tuple)):
        wlist = list(multi_scale_weights)
        if len(wlist) == 3:
            w_small, w_large, w_raw = wlist
            w_mid = 0.0
        elif len(wlist) == 4:
            w_small, w_mid, w_large, w_raw = wlist
        else:
            raise ValueError("multi_scale_weights must be length 3 or 4")
    else:
        raise ValueError("multi_scale_weights must be a list/tuple")

    # build concrete (t, weight) lists
    t_vals = []
    w_vals = []
    if w_small > 0:
        t_vals.append(t_small)
        w_vals.append(w_small)
    if w_mid > 0:
        t_vals.append(t_mid_val)
        w_vals.append(w_mid)
    if w_large > 0:
        t_vals.append(t)
        w_vals.append(w_large)

    # ----------------------------------------------------------
    # 5️⃣ Ensemble diffusion
    # ----------------------------------------------------------
    n_ensembles = max(1, int(n_ensembles))
    denoised_sum = np.zeros_like(X_arr, dtype=np.float64)

    seeds = [rnd.randint(0, 2**31 - 1) for _ in range(n_ensembles)]

    for i, seed in enumerate(seeds):
        rnd_i = np.random.RandomState(seed)

        # ----- 5.1 Random HVG subset -----
        if n_hvg is None or n_hvg >= n_genes:
            hvgs_i = np.arange(n_genes)
        else:
            hvgs_i = rnd_i.choice(hvg_pool, size=n_hvg, replace=False)

        # ----- 5.2 Jitter knn -----
        if knn_variation > 0:
            knn_factor = 1.0 + rnd_i.uniform(-knn_variation, knn_variation)
            knn_i = int(max(5, min(n_cells - 1, round(knn * knn_factor))))
        else:
            knn_i = knn

        # ----- 5.3 Jitter diffusion time -----
        if t_variation > 0:
            t_i = max(1, int(t + rnd_i.uniform(-t_variation, t_variation)))
        else:
            t_i = t

        # recompute small / mid scales for this jittered t
        t_small_i = max(1, t_i // 3)
        t_mid_i = max(1, t_i // 2)

        # build the per‑ensemble (t, w) lists
        t_vals_i, w_vals_i = [], []
        if w_small > 0:
            t_vals_i.append(t_small_i)
            w_vals_i.append(w_small)
        if w_mid > 0:
            t_vals_i.append(t_mid_i)
            w_vals_i.append(w_mid)
        if w_large > 0:
            t_vals_i.append(t_i)
            w_vals_i.append(w_large)

        # ----- 5.4 One diffusion + SVD pass -----
        den_i = _denoise_once_inner(
            X_norm=X_norm,
            libsize_raw=libsize_raw,
            libsize_sqrt=libsize_sqrt,
            hvgs=hvgs_i,
            knn=knn_i,
            t=t_i,
            n_pca=n_pca,
            decay=decay,
            knn_max=knn_max,
            random_state=rnd_i,
            n_jobs=n_jobs,
            t_vals=t_vals_i,
            w_vals=w_vals_i,
            raw_weight=w_raw,
            cumulative=cumulative,
            svd_components=svd_components,
            svd_alpha=svd_alpha,
            blend_alpha=blend_alpha,
            inverse_transform=inverse_transform,
        )

        # ----- 5.5 Gene‑wise scaling (per‑ensemble) -----
        if gene_scaling:
            den_i = _scale_by_gene_proportions(
                den_i,
                X_arr,
                lam=gene_scal_lambda,
                clip_min=gene_scale_clip_min,
                clip_max=gene_scale_clip_max,
            )

        # ----- 5.6 Tiny‑value shrinkage (per‑ensemble) -----
        if beta_shrink > 0:
            den_i = _shrink_small_values(den_i, beta=beta_shrink, thresh=shrink_thresh)

        denoised_sum += den_i

        if verbose:
            print(f"[magic_denoise] finished ensemble {i + 1}/{n_ensembles}")

    # ----------------------------------------------------------
    # 6️⃣ Average across ensembles
    # ----------------------------------------------------------
    denoised = denoised_sum / n_ensembles

    # ----------------------------------------------------------
    # 7️⃣ Optional post‑ensemble low‑rank smoothing
    # ----------------------------------------------------------
    if post_svd_alpha > 0:
        if post_svd_components is None:
            post_svd_components = max(10, min(250, int(0.05 * n_genes)))
        denoised = _post_low_rank_denoise(
            denoised,
            n_components=post_svd_components,
            alpha=post_svd_alpha,
            random_state=rnd,
        )

    # ----------------------------------------------------------
    # 8️⃣ Final gene‑wise scaling (re‑enforce Poisson constraint)
    # ----------------------------------------------------------
    if gene_scaling:
        denoised = _scale_by_gene_proportions(
            denoised,
            X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ----------------------------------------------------------
    # 9️⃣ Final tiny‑value shrinkage
    # ----------------------------------------------------------
    if beta_shrink > 0:
        denoised = _shrink_small_values(denoised, beta=beta_shrink, thresh=shrink_thresh)

    # ----------------------------------------------------------
    # 🔟 Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ----------------------------------------------------------
    # 🔚 Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return denoised
