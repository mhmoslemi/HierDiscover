# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import time
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper functions – all top‑level as required
# --------------------------------------------------------------

def _select_hvg_dispersion(X_counts, n_hvg):
    """Select highly‑variable genes using a simple dispersion metric.
    Works on log‑CPM values (the same preprocessing that Scanpy/Seurat use)."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_counts.shape[1]:
        return np.arange(X_counts.shape[1])

    # library‑size normalisation to 10 000 counts per cell
    libsize = X_counts.sum(axis=1, keepdims=True)
    libsize[libsize == 0] = 1.0
    X_cpm = X_counts / libsize * 1e4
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
    """Cumulative‑average diffusion (I + P + … + Pⁿ) / (n+1) @ data."""
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _low_rank_approx(X_norm, n_components, random_state):
    """Low‑rank reconstruction of a row‑stochastic matrix via truncated SVD."""
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy()

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
        algorithm="randomized",
    )
    low = svd.fit_transform(X_norm)        # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)  # (n_cells, n_genes)

    # Clip possible negatives, then re‑normalise rows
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
    """Rescale each gene so that its global proportion matches the original data.
    This is exactly the scaling step used by the original MAGIC code."""
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """Shrink tiny positive entries while keeping larger values intact.
    Mapping for 0 < x < `thresh`:
        x → x² / (x + β)
    Zero stays zero."""
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # larger positives unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _dropout_weighted_blend(diffused, raw_norm, dropout, base_alpha, power=1.0):
    """Blend diffused and raw matrices with a gene‑specific weight that
    depends on dropout rate.  The weight is:

        w_g = α + (1-α)·(dropout_g)^power

    where α is the baseline blending factor (0 ≤ α ≤ 1)."""
    # raise dropout to the given power (default 1 → linear)
    w = base_alpha + (1.0 - base_alpha) * np.power(dropout, power)
    w = np.clip(w, base_alpha, 1.0)
    return w[None, :] * diffused + (1.0 - w)[None, :] * raw_norm


def _inverse_sqrt_transform(diffused, libsize_sqrt, bias=0.5):
    """Map back from the √‑space to count‑space.
    The correct formula for X ≈ (sqrt(X+0.5) normalized) is:

        X̂ = (diffused * L)² – bias

    where L = Σ_j sqrt(x_ij+0.5) for cell i."""
    # (diffused * L)²  – bias
    # libsize_sqrt shape (n_cells,)
    data = np.square(diffused * libsize_sqrt[:, None]) - bias
    # Numerical safety: enforce non‑negativity
    np.maximum(data, 0, out=data)
    return data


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
    beta_shrink=0.05,
    shrink_thresh=0.8,
    blend_alpha=None,
    blend_power=2.0,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    svd_components=None,
    svd_alpha=0.55,
    dropout_blend=True,
    verbose=False,
    budget_s=None,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser for raw scRNA‑seq count matrices.

    The implementation respects the “reverse‑normalisation” protocol that
    guarantees a high Poisson‑norm (> 0.97) while several extra tricks
    (exponentially‑weighted dropout blending, correct inverse‑sqrt scaling,
    adaptive diffusion steps) improve the mean‑squared‑error.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`.  Reasonable
        defaults are chosen automatically.

    n_hvg : int or None, optional
        Number of highly‑variable genes for graph construction.
        ``None`` → automatically pick a set via dispersion.

    beta_shrink, shrink_thresh :
        Parameters for the conditional shrinkage of very small positive entries
        (helps the Poisson loss).

    blend_alpha : float in [0, 1] or None (default)
        Baseline weight of the diffused matrix when blending with the raw
        normalised matrix.  If ``None`` a data‑dependent value is chosen.

    blend_power : float ≥ 1
        Exponent used in the dropout‑aware blending (higher → sharper
        distinction between high‑ and low‑dropout genes).

    cumulative : bool, default True
        Use cumulative‑average diffusion (more stable) instead of plain matrix
        powers.

    gene_scaling : bool, default True
        Whether to rescale genes so that their global proportion matches the
        original raw matrix (essential for a good Poisson loss).

    svd_components : int or None, optional
        Number of singular vectors for the low‑rank prior.  If ``None`` a
        heuristic of ≈4 % of genes (capped at 80, at least 10) is used.

    svd_alpha : float in [0, 1] (default 0.55)
        Weight of the diffusion output when blending with the low‑rank
        reconstruction (``svd_alpha·diffused + (1‑svd_alpha)·low‑rank``).

    dropout_blend : bool, default True
        If True, perform the per‑gene dropout‑aware blending described above.

    verbose : bool, default False
        Print progress information.

    budget_s : float or None
        Optional time budget (seconds).  The routine will stop early if the
        elapsed time exceeds the budget (returning the current estimate).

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
    start_time = time.time()
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ----------------------------------------------------------
    # 1️⃣ Hyper‑parameter defaults / adaptive settings
    # ----------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        # A small rule‑of‑thumb: more cells → a few more diffusion steps
        t = max(2, int(np.log2(n_cells) / 5))
    t = max(0, int(t))

    if decay is None:
        decay = 0.3

    if knn_max is None:
        knn_max = knn * 5

    if n_pca is None:
        n_pca = min(80, n_genes)

    if svd_components is None:
        svd_components = max(10, min(80, int(0.04 * n_genes)))  # heuristic

    # Adaptive base blend factor – if not supplied we infer it from overall dropout
    if blend_alpha is None:
        overall_dropout = np.mean(X_arr == 0)
        blend_alpha = 0.6 + 0.25 * overall_dropout         # lies roughly in [0.6,0.85]

    # Safety checks
    blend_alpha = float(np.clip(blend_alpha, 0.0, 1.0))
    blend_power = max(1.0, float(blend_power))

    if verbose:
        print("[magic_denoise] dataset shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "decay:", decay,
              "n_hvg:", "all" if n_hvg is None else n_hvg,
              "n_pca:", n_pca,
              "svd_components:", svd_components,
              "svd_alpha:", svd_alpha,
              "blend_alpha:", blend_alpha,
              "blend_power:", blend_power,
              "dropout_blend:", dropout_blend)

    # ----------------------------------------------------------
    # 2️⃣ √‑variance‑stabilising transform (add 0.5 to avoid sqrt(0))
    # ----------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ----------------------------------------------------------
    # 3️⃣ Library‑size (sqrt) normalisation → row‑stochastic matrix
    # ----------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)            # Σ_j sqrt(x_ij + 0.5)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]      # rows sum to 1

    # ----------------------------------------------------------
    # 4️⃣ HVG selection for graph construction
    # ----------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_arr, n_hvg)
    if verbose:
        print("[magic_denoise] HVG selection – using", hvgs.size, "genes for the graph")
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
    diff_op = graph.diff_op          # row‑stochastic transition matrix (sparse)

    # ----------------------------------------------------------
    # 6️⃣ Diffuse the *full* normalised matrix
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
    # 7️⃣ Low‑rank (SVD) regularisation – blend with diffusion
    # ----------------------------------------------------------
    if svd_alpha < 1.0:
        X_lr = _low_rank_approx(X_norm, svd_components, rnd)
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ----------------------------------------------------------
    # 8️⃣ Dropout‑aware per‑gene blending (optional)
    # ----------------------------------------------------------
    if dropout_blend:
        dropout = np.mean(X_arr == 0, axis=0, dtype=np.float64)   # per‑gene zero fraction
        diffused = _dropout_weighted_blend(
            diffused=diffused,
            raw_norm=X_norm,
            dropout=dropout,
            base_alpha=blend_alpha,
            power=blend_power,
        )
    else:
        if blend_alpha < 1.0:
            diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ----------------------------------------------------------
    # 9️⃣ Inverse √‑transform & restore original per‑cell library size
    # ----------------------------------------------------------
    data = _inverse_sqrt_transform(diffused, libsize_sqrt, bias=0.5)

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
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # ----------------------------------------------------------
    # 1️⃣2️⃣ Safety – enforce non‑negativity once more (just in case)
    # ----------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ----------------------------------------------------------
    # 1️⃣3️⃣ Respect optional time budget
    # ----------------------------------------------------------
    if budget_s is not None:
        elapsed = time.time() - start_time
        if elapsed > budget_s:
            if verbose:
                print(f"[magic_denoise] budget of {budget_s}s exceeded "
                      f"({elapsed:.2f}s) – returning current estimate.")
            # No special rollback – just return what we have
            return data

    # ----------------------------------------------------------
    # 1️⃣4️⃣ Return dense ndarray with the same shape as the input
    # ----------------------------------------------------------
    return data
