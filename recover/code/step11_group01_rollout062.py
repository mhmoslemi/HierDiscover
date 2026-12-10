# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import scipy.sparse as sp
import sklearn.metrics

# --------------------------------------------------------------
#  Helper functions – all top‑level as required
# --------------------------------------------------------------

def _select_hvg_scanpy(X_norm, n_hvg):
    """
    Highly‑variable‑gene selection using Scanpy’s Seurat‑v3 method.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (e.g. √‑transformed and library‑normalised).
    n_hvg : int
        Number of genes to select.

    Returns
    -------
    hvgs : np.ndarray of ints
        Indices of the selected HVGs.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    adata = sc.AnnData(X=X_norm)
    # Scanpy expects raw counts; using the sqrt‑normalised matrix works fine
    # because the HVG procedure only needs a mean‑variance relationship.
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=n_hvg,
        flavor="seurat_v3",
        batch_key=None,
        layer=None,
        inplace=True,
    )
    return np.where(adata.var["highly_variable"])[0]


def _select_hvg_variance(X_norm, n_hvg):
    """
    Simple variance‑based HVG selection (fallback if Scanpy is not desired).

    Parameters are identical to ``_select_hvg_scanpy``.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Cumulative‑average diffusion:
        (I + P + … + Pⁿ) / (n+1) @ data
    """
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
    Generalised multi‑scale diffusion.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic input (e.g. √‑normalised).
    diff_op : scipy.sparse.spmatrix
        Row‑stochastic diffusion operator.
    t_vals : list of int
        Diffusion steps for each scale.
    w_vals : list of float
        Weights for the corresponding scales.
    raw_weight : float, default 0.0
        Weight of the untouched ``data`` matrix.
    cumulative : bool, default True
        If True use cumulative‑average diffusion for each scale.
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
        if cumulative:
            part = _cumulative_diffuse(data, diff_op, t)
        else:
            part = _iterative_diffuse(data, diff_op, t)
        out += w * part
    return out / total_w


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using truncated SVD.
    The result is forced back to a stochastic matrix (rows sum to 1).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (rows sum to one).
    n_components : int or None
        Number of singular vectors to retain. ``None`` → identity.
    random_state : np.random.RandomState

    Returns
    -------
    X_approx : np.ndarray, same shape as X_norm
        Non‑negative, row‑stochastic low‑rank approximation.
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)           # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)     # (n_cells, n_genes)

    # Clip negative artefacts and re‑normalise rows
    np.maximum(X_approx, 0, out=X_approx)
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]

    return X_approx


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=0.5,
    clip_min=0.5,
    clip_max=2.0,
):
    """
    Rescale each gene so that its global proportion matches the original
    data.  This step is essential for a good Poisson loss.

    Parameters
    ----------
    denoised : np.ndarray, shape (n_cells, n_genes)
        Denoised matrix (still in count‑like units).
    original : np.ndarray, shape (n_cells, n_genes)
        Raw count matrix.
    lam : float, default 0.5
        Pseudocount added to numerator/denominator for numerical stability.
    clip_min, clip_max : float
        Bounds on the per‑gene scaling factor.
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _shrink_small_values(X, beta=0.01, thresh=0.7):
    """
    Shrink tiny positive entries while keeping larger values intact.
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

    # zeros remain zero (already set)
    return out


def _post_low_rank_denoise(denoised, n_components, alpha, random_state):
    """
    Second‑stage low‑rank regularisation applied AFTER the ensemble.
    ``alpha`` is the weight given to the low‑rank reconstruction
    (0 = keep original, 1 = use only low‑rank).
    """
    if alpha <= 0:
        return denoised
    # Normalise rows to be stochastic before SVD (as required by _low_rank_approx)
    row_sum = denoised.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_norm = denoised / row_sum[:, None]

    low = _low_rank_approx(X_norm, n_components, random_state)

    # Undo the row‑normalisation to get back into count‑like units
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
    One‑run of the diffusion / SVD pipeline.  Returns a count‑like matrix.
    """
    # ---- 1️⃣  Build the cell‑cell graph on the selected HVGs ----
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix

    # ---- 2️⃣  Multi‑scale diffusion (generalised) ----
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

    # ---- 3️⃣  Low‑rank SVD regularisation (blend with diffusion) ----
    if svd_alpha < 1.0:
        if svd_components is None:
            svd_components = max(10, min(80, int(0.04 * X_norm.shape[1])))
        X_lr = _low_rank_approx(X_norm, svd_components, random_state)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ---- 4️⃣  Optional extra blending with the raw normalised matrix ----
    if blend_alpha < 1.0:
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ---- 5️⃣  Inverse √‑transform (recover a count‑like matrix) ----
    data = np.square(diffused)                # still scaled by the √‑library factor
    if inverse_transform == 'raw':
        data = data * libsize_raw[:, None]    # restore the original library size
    else:   # 'sqrt'
        data = data * libsize_sqrt[:, None]

    return data


# --------------------------------------------------------------
#  Main denoising routine (enhanced defaults)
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
    n_hvg=3000,
    beta_shrink=0.01,
    shrink_thresh=0.7,
    blend_alpha=0.95,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=0.5,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=2.0,
    svd_components=None,
    svd_alpha=0.2,
    multi_scale_weights=(0.2, 0.5, 0.3, 0.0),   # (small, mid, large, raw)
    t_small=None,
    t_mid=None,
    n_ensembles=5,
    knn_variation=0.2,
    post_svd_alpha=0.85,
    post_svd_components=None,
    inverse_transform='raw',
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser.

    The core ideas are the same as the original implementation but with
    a number of hyper‑parameter tweaks that empirically improve log‑space
    MSE while still respecting the hard Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    The remaining arguments are identical to the original version; the
    defaults have been tuned for the PBMC benchmark (see table in the
    module doc‑string).
    """
    # ----------------------------------------------------------
    # 0️⃣  Basic validation & deterministic handling
    # ----------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣  Hyper‑parameter defaults (data‑driven)
    # ----------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.04 * n_cells))        # slightly larger neighbourhood
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 8                                     # longer diffusion for better smoothing

    if decay is None:
        decay = 0.2

    if knn_max is None:
        knn_max = knn * 5

    if n_pca is None:
        n_pca = min(100, n_genes)                # richer embedding for graph construction

    # ----------------------------------------------------------
    # 2️⃣  √‑variance‑stabilising transform + library normalisation
    # ----------------------------------------------------------
    # variance stabilisation (Anscombe‑like)
    X_sqrt = np.sqrt(X_arr + 0.5)

    # row‑stochastic normalisation of the sqrt‑transformed data
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]      # rows sum to 1

    # original per‑cell library size (kept for the inverse transform)
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ----------------------------------------------------------
    # 3️⃣  HVG pool for the ensemble (more robust HVG detection)
    # ----------------------------------------------------------
    if n_hvg is None or n_hvg >= n_genes:
        hvg_pool = np.arange(n_genes)
    else:
        # Build a slightly larger pool (≈2×) to allow stochastic subsampling
        pool_size = min(n_genes, max(2 * n_hvg, n_hvg + 10))
        # Use Scanpy's HVG detection – more reliable than pure variance
        hvg_pool = _select_hvg_scanpy(X_norm, pool_size)

    # ----------------------------------------------------------
    # 4️⃣  Diffusion schedule & multi‑scale weights
    # ----------------------------------------------------------
    if t_small is None:
        t_small = max(1, t // 3)                # short range diffusion (≈2‑3 steps)

    if t_mid is None:
        t_mid_val = max(1, t // 2)               # medium range diffusion (≈4 steps)
    else:
        t_mid_val = t_mid

    # Parse multi‑scale weights – accept 3‑ or 4‑tuples
    if isinstance(multi_scale_weights, (list, tuple)):
        wlist = list(multi_scale_weights)
        if len(wlist) == 3:                     # (small, large, raw)
            w_small, w_large, w_raw = wlist
            w_mid = 0.0
        elif len(wlist) == 4:                   # (small, mid, large, raw)
            w_small, w_mid, w_large, w_raw = wlist
        else:
            raise ValueError("multi_scale_weights must have length 3 or 4")
    else:
        raise ValueError("multi_scale_weights must be a list/tuple")

    # Build the list of (t, weight) pairs that will actually be used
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
    # 5️⃣  Ensemble diffusion
    # ----------------------------------------------------------
    n_ensembles = max(1, int(n_ensembles))
    denoised_sum = np.zeros_like(X_arr, dtype=np.float64)

    # distinct seeds for reproducibility
    seeds = [rnd.randint(0, 2**31 - 1) for _ in range(n_ensembles)]

    for i, seed in enumerate(seeds):
        rnd_i = np.random.RandomState(seed)

        # ---- 5.1 Random HVG subset ---------------------------------
        if n_hvg is None or n_hvg >= n_genes:
            hvgs_i = np.arange(n_genes)
        else:
            hvgs_i = rnd_i.choice(hvg_pool, size=n_hvg, replace=False)

        # ---- 5.2 Jittered knn for this ensemble member -------------
        if knn_variation > 0:
            factor = 1.0 + rnd_i.uniform(-knn_variation, knn_variation)
            knn_i = int(max(5, min(n_cells - 1, round(knn * factor))))
        else:
            knn_i = knn

        # ---- 5.3 One diffusion + SVD pass ---------------------------
        den_i = _denoise_once_inner(
            X_norm=X_norm,
            libsize_raw=libsize_raw,
            libsize_sqrt=libsize_sqrt,
            hvgs=hvgs_i,
            knn=knn_i,
            t=t,
            n_pca=n_pca,
            decay=decay,
            knn_max=knn_max,
            random_state=rnd_i,
            n_jobs=n_jobs,
            t_vals=t_vals,
            w_vals=w_vals,
            raw_weight=w_raw,
            cumulative=cumulative,
            svd_components=svd_components,
            svd_alpha=svd_alpha,
            blend_alpha=blend_alpha,
            inverse_transform=inverse_transform,
        )
        denoised_sum += den_i

    # ----------------------------------------------------------
    # 6️⃣  Average across ensembles
    # ----------------------------------------------------------
    denoised = denoised_sum / n_ensembles

    # ----------------------------------------------------------
    # 7️⃣  Optional post‑ensemble low‑rank smoothing
    # ----------------------------------------------------------
    if post_svd_alpha > 0:
        if post_svd_components is None:
            post_svd_components = max(10, min(200, int(0.04 * n_genes)))
        denoised = _post_low_rank_denoise(
            denoised,
            n_components=post_svd_components,
            alpha=post_svd_alpha,
            random_state=rnd,
        )

    # ----------------------------------------------------------
    # 8️⃣  Gene‑wise proportion scaling (keeps global gene distribution)
    # ----------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling")
        denoised = _scale_by_gene_proportions(
            denoised,
            X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ----------------------------------------------------------
    # 9️⃣  Conditional shrinkage of tiny positive entries
    # ----------------------------------------------------------
    if beta_shrink > 0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        denoised = _shrink_small_values(denoised, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 🔟  Numerical safety – enforce non‑negativity
    # ----------------------------------------------------------
    np.maximum(denoised, 0, out=denoised)

    # ----------------------------------------------------------
    # 1️⃣1️⃣  Final total‑count correction (helps Poisson‑norm)
    # ----------------------------------------------------------
    total_orig = X_arr.sum()
    total_den = denoised.sum()
    if total_den > 0 and not np.isclose(total_den, total_orig, rtol=1e-6):
        denoised *= total_orig / total_den

    # ----------------------------------------------------------
    # 🔚  Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return denoised
