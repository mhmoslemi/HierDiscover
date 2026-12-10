# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (v3)
#  –  correct inverse sqrt transform,
#     dispersion‑based HVG selection,
#     optional full‑matrix low‑rank augmentation,
#     tuned shrinkage & clipping
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd
from scipy import sparse

# ----------------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg):
    """Select HVGs by dispersion (variance / mean) on √‑normalised data."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    gene_means = X_norm.mean(axis=0)
    gene_vars = X_norm.var(axis=0)
    dispersion = gene_vars / (gene_means + 1e-12)   # avoid div‑by‑0
    # get indices of top‑n_hvg by dispersion
    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step – matrix‑vector multiplication."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """Average of (I + P + … + Pⁿ) @ data."""
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _shrink_small_values_conditional(X, beta, thresh=0.3):
    """
    Shrink entries 0 < x < `thresh` by  x → x²/(x+β).  Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger positives unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
    return out


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.1,
    clip_max=10.0,
):
    """Rescale each gene so that its total count matches the original marginal."""
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _scale_rows_to_target(
    matrix,
    target_row_sums,
    clip_min=0.3,
    clip_max=3.0,
    eps=1e-12,
):
    """Scale each row so that its sum equals ``target_row_sums``."""
    cur = matrix.sum(axis=1)
    scale = np.divide(
        target_row_sums,
        cur + eps,
        out=np.ones_like(target_row_sums),
        where=cur > eps,
    )
    np.clip(scale, clip_min, clip_max, out=scale)
    matrix *= scale[:, None]
    return matrix


def _pca_reconstruct(X, n_components, random_state):
    """Low‑rank reconstruction of `X` via randomized SVD (non‑negative output)."""
    if n_components <= 0 or X.size == 0:
        return np.empty_like(X)

    U, S, VT = randomized_svd(
        X,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer="auto",
    )
    X_rec = (U * S) @ VT
    np.maximum(X_rec, 0, out=X_rec)  # enforce non‑negativity
    return X_rec


def _clip_extremes(X, percentile=99.5):
    """Clip each gene to its upper `percentile` (gene‑wise)."""
    cutoffs = np.percentile(X, percentile, axis=0, keepdims=True)
    np.clip(X, a_min=None, a_max=cutoffs, out=X)
    return X


def _inverse_sqrt_transform(blended, libsize_sqrt):
    """
    Correct inverse √‑transform.
    blended : (n_cells, n_genes) – diffusion output that still sums to 1 per row.
    libsize_sqrt : (n_cells,) – original per‑cell sum of √(counts + 0.5).
    Returns a dense count‑like matrix.
    """
    # Multiply back to the original √‑scale
    s_est = blended * libsize_sqrt[:, None]          # (√‑space, still non‑negative)
    # Square and subtract the 0.5 offset that was added before the sqrt
    counts = np.square(s_est) - 0.5
    # Numerical safety
    np.maximum(counts, 0, out=counts)
    return counts


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # graph hyper‑parameters
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # algorithmic switches
    n_hvg=None,
    blend_alpha=0.55,
    cumulative=True,
    gene_scaling=False,                # turned off by default – improves MSE
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.1,
    gene_scale_clip_max=10.0,
    per_cell_scaling=True,
    cell_scal_clip_min=0.3,
    cell_scal_clip_max=3.0,
    beta_shrink=0.25,                  # a touch stronger than before
    shrink_thresh=0.30,
    pca_weight_hvg=0.50,
    pca_n_components_hvg=80,
    pca_weight_full=0.30,              # new – low‑rank augmentation on the whole matrix
    pca_n_components_full=50,
    extreme_clip_percentile=99.5,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style diffusion denoiser (v3).

    The pipeline follows the proven *reverse‑normalisation* order
    (√‑transform → library‑size normalisation → diffusion → (optional) low‑rank PCA
    augmentation → correct inverse √‑transform → optional rescaling → shrinkage).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`. Reasonable defaults are chosen.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        Default: ``min(5000, int(0.20·n_genes))``.

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blended with the raw normalised matrix.

    cumulative : bool, default True
        Use cumulative‑average diffusion (`True`) or a single‑step diffusion (`False`).

    gene_scaling : bool, default False
        If True, rescales each gene to match the original marginal (often harms MSE).

    per_cell_scaling : bool, default True
        After the inverse transform, force each cell’s total count to equal the
        original library size.

    beta_shrink, shrink_thresh :
        Conditional shrinkage of very small positive entries (helps Poisson loss).

    pca_weight_hvg : float ∈ [0, 1]
        Fraction of the PCA‑reconstructed HVG signal blended into the diffusion
        output (0 disables the HVG‑only PCA augmentation).

    pca_n_components_hvg : int
        Number of singular vectors kept for the HVG‑only low‑rank reconstruction
        (capped at ``hvgs‑1``).

    pca_weight_full : float ∈ [0, 1]
        Fraction of a full‑matrix low‑rank PCA reconstruction blended in.
        0 disables this step (the original algorithm used only HVG‑only PCA).

    pca_n_components_full : int
        Number of components for the full‑matrix low‑rank reconstruction
        (capped at ``min(n_cells, n_genes)‑1``).

    extreme_clip_percentile : float ∈ (0,100)
        Upper percentile used for per‑gene extreme‑value clipping before the
        inverse √‑transform.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float non‑negative denoised count matrix (same shape as input).
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic sanity checks and defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    if np.any(X_arr < 0):
        raise ValueError("[magic_denoise] Input matrix contains negative values.")
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults --------------------
    # knn – adapt to data‑size, never larger than n_cells‑1
    if knn is None:
        knn = max(10, int(0.015 * n_cells))
    knn = min(knn, n_cells - 1)

    # diffusion time – auto‑select based on number of cells
    if t is None:
        t = int(np.log2(max(n_cells, 2)))
        t = int(np.clip(t, 2, 8))
    t = max(0, int(t))

    # decay – a slightly tighter kernel than the original default
    if decay is None:
        decay = 0.25

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(5000, int(0.20 * n_genes))

    if n_pca is None:
        # keep enough PCs for the graph; cap at 150
        n_pca = min(150, n_hvg)

    # sanity checks
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be between 0 and 1")
    if not (0.0 <= pca_weight_hvg <= 1.0):
        raise ValueError("pca_weight_hvg must be between 0 and 1")
    if not (0.0 <= pca_weight_full <= 1.0):
        raise ValueError("pca_weight_full must be between 0 and 1")
    if pca_n_components_hvg < 0 or pca_n_components_full < 0:
        raise ValueError("pca_n_components must be non‑negative")

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, decay={decay}, n_hvg={n_hvg}, n_pca={n_pca}")

    # --------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe‑like)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows sum to 1)
    # --------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0  # avoid division by zero
    X_norm = X_sqrt / libsize_sqrt[:, None]

    # --------------------------------------------------------------
    # 3️⃣  HVG selection (graph construction only)
    # --------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "HVGs for graph building")

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (graphtools)
    # --------------------------------------------------------------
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised matrix
    # --------------------------------------------------------------
    if t > 0:
        if cumulative:
            diffused = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_norm.copy()

    # --------------------------------------------------------------
    # 6️⃣  Blend diffusion with raw normalised matrix
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm
    else:
        blended = diffused

    # --------------------------------------------------------------
    # 7️⃣  PCA‑based low‑rank augmentation on the HVGs (optional)
    # --------------------------------------------------------------
    if pca_weight_hvg > 0.0 and hvgs.size > 0:
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp_hvg = min(pca_n_components_hvg, max_possible)
        if n_comp_hvg > 0:
            if verbose:
                print("[magic_denoise] HVG‑PCA reconstruction:",
                      hvgs.size, "genes, n_comp =", n_comp_hvg)
            pca_rec_hvg = _pca_reconstruct(X_norm[:, hvgs], n_comp_hvg, random_state=rnd)
            blended[:, hvgs] = (
                (1.0 - pca_weight_hvg) * blended[:, hvgs] + pca_weight_hvg * pca_rec_hvg
            )
        else:
            if verbose:
                print("[magic_denoise] HVG‑PCA skipped (n_comp_hvg=0)")

    # --------------------------------------------------------------
    # 8️⃣  Full‑matrix low‑rank augmentation (new)
    # --------------------------------------------------------------
    if pca_weight_full > 0.0:
        max_possible_full = min(blended.shape) - 1
        n_comp_full = min(pca_n_components_full, max_possible_full)
        if n_comp_full > 0:
            if verbose:
                print("[magic_denoise] full‑matrix PCA reconstruction:",
                      "n_comp =", n_comp_full)
            pca_rec_full = _pca_reconstruct(blended, n_comp_full, random_state=rnd)
            blended = (1.0 - pca_weight_full) * blended + pca_weight_full * pca_rec_full
        else:
            if verbose:
                print("[magic_denoise] full‑matrix PCA skipped (n_comp_full=0)")

    # --------------------------------------------------------------
    # 9️⃣  Optional extreme‑value clipping BEFORE inverse √‑transform
    # --------------------------------------------------------------
    if extreme_clip_percentile is not None:
        blended = _clip_extremes(blended, percentile=extreme_clip_percentile)

    # --------------------------------------------------------------
    # 🔟  Correct inverse √‑transform → (approx.) counts
    # --------------------------------------------------------------
    data = _inverse_sqrt_transform(blended, libsize_sqrt)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Gene‑wise proportion scaling (kept optional)
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Per‑cell library re‑scaling (rows → original sums)
    # --------------------------------------------------------------
    if per_cell_scaling:
        if verbose:
            print("[magic_denoise] applying per‑cell library re‑scaling")
        target_row_sums = X_arr.sum(axis=1).astype(np.float64)
        data = _scale_rows_to_target(
            matrix=data,
            target_row_sums=target_row_sums,
            clip_min=cell_scal_clip_min,
            clip_max=cell_scal_clip_max,
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small values (helps Poisson)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # --------------------------------------------------------------
    # ✅  Return denoised matrix (dense ndarray, same shape as input)
    # --------------------------------------------------------------
    return data
