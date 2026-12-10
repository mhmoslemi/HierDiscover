# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style diffusion denoiser (improved version)
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd

# ----------------------------------------------------------------------
#  Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """Select the `n_hvg` most variable genes (column indices)."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step – matrix‑vector multiplication."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """Simple arithmetic‑mean cumulative diffusion (old behaviour)."""
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _weighted_cumulative_diffuse(data, diff_op, n_iter, decay_factor=0.85):
    """
    Weighted cumulative diffusion:
        sum_{i=0}^{n_iter} w_i * (P^i @ data)  /  sum_i w_i,
    where w_i = decay_factor**i (geometric decay).
    """
    weight = 1.0
    accum = data * weight
    sum_weights = weight
    cur = data
    for _ in range(1, n_iter + 1):
        cur = _diffuse_once(cur, diff_op)
        weight *= decay_factor
        accum += weight * cur
        sum_weights += weight
    return accum / sum_weights


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress entries 0 < x < `thresh` by   x → x²/(x+β) .
    Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]
    return out


def _scale_by_gene_proportions(denoised, original, lam=1.0,
                               clip_min=0.2, clip_max=5.0):
    """
    Rescale each gene so that its total count matches the original marginal.
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _scale_rows_to_target(matrix, target_row_sums,
                          clip_min=0.5, clip_max=2.0, eps=1e-12):
    """
    Scale each row so that its sum equals the corresponding target value.
    """
    cur = matrix.sum(axis=1)
    scale = np.divide(target_row_sums, cur + eps,
                      out=np.ones_like(target_row_sums), where=cur > eps)
    np.clip(scale, clip_min, clip_max, out=scale)
    matrix *= scale[:, None]
    return matrix


def _pca_reconstruct_hvg(X_norm, hvgs, n_components, random_state):
    """Low‑rank reconstruction of the HVG sub‑matrix using randomized SVD."""
    if n_components <= 0 or hvgs.size == 0:
        return np.empty((X_norm.shape[0], 0), dtype=np.float64)

    X_hvg = X_norm[:, hvgs]
    U, S, VT = randomized_svd(
        X_hvg,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer='auto',
    )
    X_rec = (U * S) @ VT
    np.maximum(X_rec, 0, out=X_rec)   # enforce non‑negativity
    return X_rec


def _pca_reconstruct_full(X_norm, n_components, random_state):
    """Low‑rank reconstruction of the full matrix using randomized SVD."""
    if n_components <= 0:
        return np.empty_like(X_norm)

    U, S, VT = randomized_svd(
        X_norm,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer='auto',
    )
    X_rec = (U * S) @ VT
    np.maximum(X_rec, 0, out=X_rec)
    return X_rec


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    # Graph / diffusion parameters
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # HVG selection
    n_hvg=None,
    # Diffusion blending
    blend_alpha=0.9,
    cumulative=True,
    cumulative_weight_decay=0.85,
    # Low‑rank augmentation
    pca_hvg_weight=0.5,
    pca_hvg_n_components=80,
    pca_full_weight=0.35,
    pca_full_n_components=40,
    # Shrinkage of tiny positives
    beta_shrink=0.12,
    shrink_thresh=0.5,
    # Gene‑wise scaling
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.25,
    gene_scale_clip_max=5.0,
    # Per‑cell scaling
    per_cell_scaling=True,
    cell_scal_clip_min=0.5,
    cell_scal_clip_max=2.0,
    # Verbosity
    verbose=False,
    **kwargs,
):
    """
    Improved MAGIC‑style diffusion denoiser.

    The algorithm follows the *reversed‑normalisation* principle:
    1) sqrt‑transform raw counts (Anscombe variance stabilisation);
    2) row‑normalise in sqrt‑space;
    3) build a cell‑cell graph and diffuse;
    4) (optional) blend diffused and raw signals;
    5) add low‑rank PCA reconstructions (HVG‑only and full‑matrix);
    6) invert the sqrt‑transform and restore library sizes;
    7) gene‑wise proportion scaling;
    8) per‑cell library re‑scaling;
    9) aggressive conditional shrinkage of tiny positive values.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`. Reasonable defaults are chosen.

    n_hvg : int or None
        Number of highly‑variable genes for the graph. ``None`` → ``min(6000,
        0.35·n_genes)``.

    blend_alpha : float in [0, 1]
        Weight of the diffused matrix when blended with the raw normalised one.

    cumulative : bool, default True
        Use cumulative diffusion (average of powers). If ``True`` the
        geometric‑weighted version is used.

    cumulative_weight_decay : float in (0, 1)
        Geometric decay factor for the weighted cumulative diffusion. Ignored
        when ``cumulative=False``.

    pca_hvg_weight, pca_full_weight : float in [0, 1]
        Fraction of PCA‑reconstructed signal that is mixed into the diffusion
        output (0 disables the augmentation).

    pca_hvg_n_components, pca_full_n_components : int
        Number of singular vectors kept for the respective low‑rank reconstruction.

    beta_shrink, shrink_thresh :
        Parameters for the conditional small‑value shrinkage.

    gene_scaling, gene_scal_* :
        Parameters for the gene‑wise proportion scaling step.

    per_cell_scaling, cell_scal_* :
        Parameters for per‑cell library scaling.

    verbose : bool, default False
        Print progress information when set.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float non‑negative denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks and defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Dense view – required for most downstream steps
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults --------------------
    if knn is None:
        # ~4 % of the cells, at least 15 neighbours
        knn = max(15, int(0.04 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 7  # longer diffusion than the original implementation

    if decay is None:
        decay = 0.20  # sharper kernel → more local smoothing

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(6000, int(0.35 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    # sanity checks for user‑supplied parameters
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be between 0 and 1")
    if not (0.0 <= pca_hvg_weight <= 1.0):
        raise ValueError("pca_hvg_weight must be between 0 and 1")
    if not (0.0 <= pca_full_weight <= 1.0):
        raise ValueError("pca_full_weight must be between 0 and 1")
    if pca_hvg_n_components < 0 or pca_full_n_components < 0:
        raise ValueError("Number of PCA components must be non‑negative")
    if not (0.0 < cumulative_weight_decay < 1.0):
        raise ValueError("cumulative_weight_decay must be in (0, 1)")

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params:",
              f"knn={knn}, t={t}, decay={decay}, n_hvg={n_hvg}")
        print("[magic_denoise] blend_alpha=", blend_alpha,
              "cumulative_weight_decay=", cumulative_weight_decay)
        print("[magic_denoise] pca_hvg_weight=", pca_hvg_weight,
              "pca_full_weight=", pca_full_weight)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transform (Anscombe)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows sum to 1)
    # ------------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]   # shape (cells, genes)

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (graph construction only)
    # ------------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size,
              "high‑var genes for the graph")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build cell‑cell graph (graphtools)
    # ------------------------------------------------------------------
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix (sparse CSR)

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised matrix
    # ------------------------------------------------------------------
    if t > 0:
        if cumulative:
            if cumulative_weight_decay is not None:
                diffused = _weighted_cumulative_diffuse(
                    X_norm, diff_op, t, decay_factor=cumulative_weight_decay
                )
            else:
                diffused = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_norm.copy()

    # ------------------------------------------------------------------
    # 6️⃣  Blend diffusion with raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm
    else:
        blended = diffused

    # ------------------------------------------------------------------
    # 7️⃣  PCA‑based low‑rank augmentation on HVGs (optional)
    # ------------------------------------------------------------------
    if pca_hvg_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp_hvg = min(pca_hvg_n_components, max_possible)
        if n_comp_hvg > 0:
            if verbose:
                print("[magic_denoise] HVG‑PCA reconstruction:",
                      n_comp_hvg, "components")
            pca_hvg_rec = _pca_reconstruct_hvg(
                X_norm, hvgs, n_comp_hvg, random_state=rnd
            )
            blended[:, hvgs] = ((1.0 - pca_hvg_weight) * blended[:, hvgs] +
                               pca_hvg_weight * pca_hvg_rec)

    # ------------------------------------------------------------------
    # 8️⃣  Full‑matrix low‑rank augmentation (optional)
    # ------------------------------------------------------------------
    if pca_full_weight > 0.0:
        max_possible_full = min(blended.shape[0] - 1, blended.shape[1] - 1)
        n_comp_full = min(pca_full_n_components, max_possible_full)
        if n_comp_full > 0:
            if verbose:
                print("[magic_denoise] full‑matrix PCA reconstruction:",
                      n_comp_full, "components")
            pca_full_rec = _pca_reconstruct_full(
                X_norm, n_comp_full, random_state=rnd
            )
            blended = ((1.0 - pca_full_weight) * blended +
                       pca_full_weight * pca_full_rec)

    # ------------------------------------------------------------------
    # 9️⃣  Inverse √‑transform → (approx.) counts and restore per‑cell library size
    # ------------------------------------------------------------------
    data = np.square(blended)                     # back to count‑like space
    data = data * libsize_sqrt[:, None]           # re‑apply per‑cell library factor

    # ------------------------------------------------------------------
    # 🔟  Gene‑wise proportion scaling (keeps global gene distribution)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Per‑cell library re‑scaling (rows → original sums)
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of very small positive values
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        data = _shrink_small_values_conditional(
            data, beta_shrink, shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # ------------------------------------------------------------------
    # ✅  Return denoised matrix (dense ndarray, same shape as input)
    # ------------------------------------------------------------------
    return data
