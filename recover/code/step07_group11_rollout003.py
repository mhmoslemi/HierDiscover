# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑optimised, adaptive hyper‑params)
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd

# ----------------------------------------------------------------------
#  Helper functions (unchanged – pure NumPy / SciPy)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """Select the most variable genes from a row‑normalised matrix."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_power(data, diff_op, t):
    """Apply a plain power‑diffusion (Pⁱ·data, i=1,…,t)."""
    cur = data
    for _ in range(t):
        cur = diff_op.dot(cur)
    return cur


def _cumulative_diffuse(data, diff_op, t):
    """Compute (I + P + … + Pᵗ) / (t+1) @ data."""
    accum = data.copy()
    cur = data
    for _ in range(t):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (t + 1)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """Shrink very small positive entries; zeros stay zero."""
    X = np.asarray(X, dtype=np.float32, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float32)

    xs = X[small_mask]
    out[small_mask] = (xs * xs) / (xs + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.5,
    clip_max=2.0,
):
    """Rescale each gene so that its global proportion matches the original data."""
    orig_gene_sum = original.sum(axis=0).astype(np.float32)
    den_gene_sum = denoised.sum(axis=0).astype(np.float32)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _pca_reconstruct_hvg(X_norm, hvgs, n_components, random_state):
    """Low‑rank reconstruction of the HVG sub‑matrix via randomized SVD."""
    if n_components <= 0 or hvgs.size == 0:
        return np.empty((X_norm.shape[0], 0), dtype=np.float32)

    X_hvg = X_norm[:, hvgs]

    U, S, VT = randomized_svd(
        X_hvg,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer="auto",
    )
    X_rec = (U @ (np.diag(S) @ VT)).astype(np.float32)
    np.maximum(X_rec, 0, out=X_rec)  # enforce non‑negativity
    return X_rec


# ----------------------------------------------------------------------
#  Main denoising routine (adaptive hyper‑parameters)
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    # --- graph / diffusion -------------------------------------------------
    knn=None,
    t=None,
    decay=None,
    knn_max=None,
    n_pca=None,
    random_state=None,
    n_jobs=2,
    # --- HVG selection ----------------------------------------------------
    n_hvg=None,
    # --- blending ---------------------------------------------------------
    blend_alpha=None,          # weight of diffused matrix (α)
    cumulative_blend=True,    # blend power + cumulative diffusion
    # --- PCA augmentation -------------------------------------------------
    pca_weight=None,
    pca_n_components=None,
    # --- gene‑wise scaling ------------------------------------------------
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.5,
    gene_scale_clip_max=2.0,
    # --- small‑value shrinkage --------------------------------------------
    beta_shrink=None,
    shrink_thresh=None,
    # --- final clipping (optional, reduces outlier MSE) --------------------
    clip_outliers=True,
    outlier_percentile=99.9,
    # --- verbosity --------------------------------------------------------
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an adaptive MAGIC‑style
    diffusion pipeline.  The implementation follows the *reverse normalisation*
    principle (√‑transform → library‑size normalisation → diffusion → inverse
    √‑transform) and automatically tunes almost all hyper‑parameters to the data
    characteristics (mainly number of cells, genes and overall dropout rate).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).  The function returns a
        dense ``float32`` matrix of the same shape.

    The remaining arguments are grouped into logical blocks; most of them have
    sensible defaults that are *over‑ridden automatically* when they are left
    as ``None``.  This makes the function drop‑in compatible with the original
    signature while still allowing full customisation.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative, float‑type denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic checks & conversion
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float32, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------------------------------------------------------
    # 1️⃣ Data statistics (used for adaptive defaults)
    # ------------------------------------------------------------------
    zero_fraction = (X_arr == 0).mean()                     # overall dropout
    mean_counts_per_cell = X_arr.mean(axis=1).mean()        # library size proxy
    total_counts = X_arr.sum()

    # ------------------------------------------------------------------
    # 2️⃣ Adaptive hyper‑parameter defaults (PBMC‑oriented)
    # ------------------------------------------------------------------
    # ---- knn ---------------------------------------------------------
    if knn is None:
        # a smaller knn for highly sparse data, larger otherwise
        knn = max(5, int(0.015 * n_cells))
        if zero_fraction > 0.6:
            knn = max(5, int(0.01 * n_cells))
    knn = min(knn, n_cells - 1)

    # ---- diffusion steps (t) -----------------------------------------
    if t is None:
        t = 2 if zero_fraction > 0.55 else 3
    t = max(0, int(t))

    # ---- decay (Gaussian kernel width) --------------------------------
    if decay is None:
        decay = 0.3 if zero_fraction > 0.55 else 0.5

    # ---- knn_max ------------------------------------------------------
    if knn_max is None:
        knn_max = knn * 5

    # ---- highly‑variable genes ----------------------------------------
    if n_hvg is None:
        n_hvg = min(6000, int(0.40 * n_genes))

    # ---- PCA dimensionality for graph construction --------------------
    if n_pca is None:
        n_pca = min(80, n_hvg, n_cells // 2)

    # ---- blending weight ------------------------------------------------
    if blend_alpha is None:
        blend_alpha = 0.4 if zero_fraction > 0.55 else 0.6
    blend_alpha = float(blend_alpha)
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be in [0, 1]")

    # ---- PCA augmentation ---------------------------------------------
    if pca_weight is None:
        pca_weight = 0.35 if zero_fraction > 0.55 else 0.20
    pca_weight = float(pca_weight)

    if pca_n_components is None:
        # ensure we never ask for more components than possible
        pca_n_components = min(120, n_hvg, n_cells - 1)

    # ---- Gene‑wise scaling --------------------------------------------
    if gene_scaling:
        # loosen clipping for dense data (helps MSE) and tighten for sparse
        if zero_fraction > 0.55:
            gene_scale_clip_min, gene_scale_clip_max = 0.3, 3.0
        else:
            gene_scale_clip_min, gene_scale_clip_max = 0.5, 2.0

    # ---- Small‑value shrinkage -----------------------------------------
    if beta_shrink is None:
        beta_shrink = 0.015 if zero_fraction > 0.55 else 0.02
    if shrink_thresh is None:
        shrink_thresh = 0.3 if zero_fraction > 0.55 else 0.5

    # ------------------------------------------------------------------
    # 3️⃣ √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)          # (cells, genes), float32

    # ------------------------------------------------------------------
    # 4️⃣ Library‑size normalisation *in the √‑space* (row‑sums → 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)      # (cells,)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # each row sums to 1

    # ------------------------------------------------------------------
    # 5️⃣ HVG selection (only for graph construction)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG count:", hvgs.size)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 6️⃣ Build cell‑cell graph (graphtools)
    # ------------------------------------------------------------------
    if verbose:
        print("[magic_denoise] building graph: knn=%d, decay=%.2f, n_pca=%d"
              % (knn, decay, n_pca))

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
    diff_op = graph.diff_op               # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 7️⃣ Diffuse the *full* normalised matrix
    # ------------------------------------------------------------------
    if t > 0:
        diffused_power = _diffuse_power(X_norm, diff_op, t)
        diffused_cum = _cumulative_diffuse(X_norm, diff_op, t) if cumulative_blend else diffused_power
        # blend the two diffusions (if cumulative_blend=True they are different)
        diffused = (diffused_power + diffused_cum) / 2.0
    else:
        diffused = X_norm.copy()

    # ------------------------------------------------------------------
    # 8️⃣ Blend diffusion with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm
    else:
        blended = diffused

    # ------------------------------------------------------------------
    # 9️⃣ Optional PCA‑based low‑rank augmentation on HVGs
    # ------------------------------------------------------------------
    if pca_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp = min(pca_n_components, max_possible)
        if n_comp > 0:
            if verbose:
                print("[magic_denoise] PCA reconstruction: %d comps on %d HVGs"
                      % (n_comp, hvgs.size))
            pca_rec = _pca_reconstruct_hvg(X_norm, hvgs, n_comp, random_state=rnd)
            # blend the PCA reconstruction into the HVG columns only
            blended[:, hvgs] = (
                (1.0 - pca_weight) * blended[:, hvgs] + pca_weight * pca_rec
            )
        elif verbose:
            print("[magic_denoise] skipped PCA (n_comp=0)")

    # ------------------------------------------------------------------
    # 🔟 Inverse √‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(blended, dtype=np.float32)          # back to (pseudo‑)counts
    data = data * libsize_sqrt[:, None]                 # restore original library size

    # ------------------------------------------------------------------
    # 🔧 Gene‑wise proportion scaling (keeps global gene distribution)
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] gene‑wise proportion scaling "
                  f"(lam={gene_scal_lambda})")
        data = _scale_by_gene_proportions(
            denoised=data,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ------------------------------------------------------------------
    # 🔢 Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] shrink small values (β=%g, thresh=%g)"
                  % (beta_shrink, shrink_thresh))
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ------------------------------------------------------------------
    # 📈 Optional clipping of extreme outliers (reduces MSE)
    # ------------------------------------------------------------------
    if clip_outliers:
        # compute a global high‑percentile threshold and clip
        high_thr = np.percentile(data, outlier_percentile)
        if verbose:
            print("[magic_denoise] clipping values > %.2f (%.2f‑th percentile)"
                  % (high_thr, outlier_percentile))
        np.clip(data, 0, high_thr, out=data)

    # ------------------------------------------------------------------
    # ✅  Final safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # 🎯  Return dense ndarray (same shape as the input)
    # ------------------------------------------------------------------
    return data
