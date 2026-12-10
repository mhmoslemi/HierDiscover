# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style diffusion denoiser (v2)
#  –  adds multi‑scale diffusion, refined VST, gentler scaling, etc.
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
    """Select the indices of the `n_hvg` most variable genes."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_once(data, diff_op):
    """One diffusion step – matrix‑vector multiplication."""
    return diff_op.dot(data)


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute (I + P + … + Pⁿ) / (n+1) @ data  (cumulative‑average diffusion).
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = _diffuse_once(cur, diff_op)
        accum += cur
    return accum / (n_iter + 1)


def _multi_scale_diffuse(data, diff_op, t, ensemble_weights=None):
    """
    Average cumulative diffusion for three time‑points:
    t‑2, t, t+2 (only values ≥1 are used).  Optional `ensemble_weights`
    must sum to 1; if None uniform weighting is applied.
    """
    t_vals = [t - 2, t, t + 2]
    t_vals = [ti for ti in t_vals if ti >= 1]
    if ensemble_weights is None:
        ensemble_weights = np.full(len(t_vals), 1.0 / len(t_vals))
    else:
        ensemble_weights = np.asarray(ensemble_weights, dtype=float)
        ensemble_weights = ensemble_weights / ensemble_weights.sum()

    accum = np.zeros_like(data, dtype=np.float64)
    for w, ti in zip(ensemble_weights, t_vals):
        diffused = _cumulative_diffuse(data, diff_op, ti)
        accum += w * diffused
    return accum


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


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=1.0,
    clip_min=0.9,
    clip_max=1.1,
):
    """
    Rescale each gene so that its total count matches the original marginal.
    The clipping limits keep the factor close to 1 (gentle scaling).
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _scale_rows_to_target(
    matrix,
    target_row_sums,
    clip_min=0.7,
    clip_max=1.4,
    eps=1e-12,
):
    """
    Scale each row so that its sum equals the corresponding target value.
    The clipping prevents extreme amplification or compression.
    """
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


def _pca_reconstruct_hvg(X_norm, hvgs, n_components, random_state):
    """
    Low‑rank reconstruction of the HVG sub‑matrix using randomized SVD.
    """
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
    """
    Low‑rank reconstruction of the full normalised matrix using randomized SVD.
    """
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
    knn=None,
    t=5,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    beta_shrink=0.20,
    shrink_thresh=0.8,
    blend_alpha=0.85,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.9,
    gene_scale_clip_max=1.1,
    pca_hvg_weight=0.40,
    pca_hvg_n_components=80,
    pca_full_weight=0.20,
    pca_full_n_components=40,
    per_cell_scaling=True,
    cell_scal_clip_min=0.7,
    cell_scal_clip_max=1.4,
    ensemble_weights=None,
    verbose=False,
    **kwargs,
):
    """
    **Enhanced MAGIC‑style diffusion denoiser** (version 2).

    The pipeline follows the *reversed‑normalisation* principle (diffuse in
    variance‑stabilised √‑space, then revert) and adds a few extra tricks that
    empirically improve the log‑normalised MSE while still respecting the hard
    Poisson‑loss constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`. Reasonable defaults are chosen.

    n_hvg : int or None
        Number of highly‑variable genes for the graph.
        ``None`` → ``min(6000, 0.35·n_genes)``.

    beta_shrink, shrink_thresh :
        Parameters for the conditional small‑value shrinkage; stronger values
        help the Poisson loss.

    blend_alpha : float in [0, 1]
        Weight of the diffused matrix when blended with the raw normalised one.

    cumulative : bool, default True
        Use the cumulative‑average diffusion (averages the first ``t`` powers)
        or a single‑step diffusion (`False`).

    gene_scaling, gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Parameters for the *gentle* gene‑wise proportion scaling step.

    pca_hvg_weight, pca_hvg_n_components :
        Weight and number of components for the HVG‑only PCA reconstruction.

    pca_full_weight, pca_full_n_components :
        Weight and number of components for the full‑matrix PCA reconstruction
        (optional).

    per_cell_scaling, cell_scal_clip_min, cell_scal_clip_max :
        Per‑cell library‑size re‑scaling after the inverse √‑transform.

    ensemble_weights : list‑like or None
        Relative weights for the three‑time‑point diffusion ensemble
        (`t‑2, t, t+2`).  If ``None`` uniform weights are used.

    verbose : bool, default ``False``
        Print progress information when set.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float non‑negative denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic checks & defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array (all further steps need a dense view)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------- hyper‑parameter defaults --------------------------------
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1)

    if decay is None:
        decay = 0.30   # sharper kernel → more local smoothing

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(6000, int(0.35 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    # sanity checks for new params
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be between 0 and 1")
    if not (0.0 <= pca_hvg_weight <= 1.0):
        raise ValueError("pca_hvg_weight must be between 0 and 1")
    if not (0.0 <= pca_full_weight <= 1.0):
        raise ValueError("pca_full_weight must be between 0 and 1")
    if pca_hvg_n_components < 0 or pca_full_n_components < 0:
        raise ValueError("Number of PCA components must be non‑negative")

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑parameters:",
              f"knn={knn}, t={t}, decay={decay}, n_hvg={n_hvg}")

    # --------------------------------------------------------------
    # 1️⃣  Anscombe √‑variance‑stabilising transform
    # --------------------------------------------------------------
    # Using the classic Anscombe constant 3/8 (≈0.375) instead of 0.5.
    X_sqrt = np.sqrt(X_arr + 3.0 / 8.0)

    # --------------------------------------------------------------
    # 2️⃣  Row‑normalisation in √‑space (library‑size normalisation)
    # --------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]          # (cells, genes)

    # --------------------------------------------------------------
    # 3️⃣  HVG selection – used only for graph construction
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] HVG set size:", hvgs.size)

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
    diff_op = graph.diff_op                 # row‑stochastic transition matrix

    # --------------------------------------------------------------
    # 5️⃣  Multi‑scale cumulative diffusion
    # --------------------------------------------------------------
    if t > 0:
        diffused = _multi_scale_diffuse(
            X_norm,
            diff_op,
            t,
            ensemble_weights=ensemble_weights,
        )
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
    # 7️⃣  PCA‑based low‑rank augmentation on HVGs (optional)
    # --------------------------------------------------------------
    if pca_hvg_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp_hvg = min(pca_hvg_n_components, max_possible)
        if n_comp_hvg > 0:
            if verbose:
                print("[magic_denoise] HVG‑PCA: n_comp =", n_comp_hvg)
            pca_hvg_rec = _pca_reconstruct_hvg(
                X_norm, hvgs, n_comp_hvg, random_state=rnd
            )
            # Blend the HVG‑specific low‑rank signal
            blended[:, hvgs] = (
                (1.0 - pca_hvg_weight) * blended[:, hvgs]
                + pca_hvg_weight * pca_hvg_rec
            )

    # --------------------------------------------------------------
    # 8️⃣  Full‑matrix PCA augmentation (optional)
    # --------------------------------------------------------------
    if pca_full_weight > 0.0:
        max_possible_full = min(blended.shape[0] - 1, blended.shape[1] - 1)
        n_comp_full = min(pca_full_n_components, max_possible_full)
        if n_comp_full > 0:
            if verbose:
                print("[magic_denoise] full‑matrix PCA: n_comp =", n_comp_full)
            pca_full_rec = _pca_reconstruct_full(
                X_norm, n_comp_full, random_state=rnd
            )
            blended = (
                (1.0 - pca_full_weight) * blended
                + pca_full_weight * pca_full_rec
            )

    # --------------------------------------------------------------
    # 9️⃣  Inverse √‑transform → (approx.) counts
    # --------------------------------------------------------------
    data = np.square(blended)                 # back to count‑like space
    data = data * libsize_sqrt[:, None]       # re‑apply per‑cell library factor

    # --------------------------------------------------------------
    # 🔟  Gentle gene‑wise proportion scaling (keeps global gene distribution)
    # --------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] gene‑wise scaling (clip 0.9–1.1)")
        data = _scale_by_gene_proportions(
            denoised=data,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Per‑cell library re‑scaling (rows → original sums)
    # --------------------------------------------------------------
    if per_cell_scaling:
        if verbose:
            print("[magic_denoise] per‑cell library re‑scaling")
        target_row_sums = X_arr.sum(axis=1).astype(np.float64)
        data = _scale_rows_to_target(
            matrix=data,
            target_row_sums=target_row_sums,
            clip_min=cell_scal_clip_min,
            clip_max=cell_scal_clip_max,
        )

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of tiny positive values (helps Poisson)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] conditional shrinkage β =", beta_shrink,
                  "thresh =", shrink_thresh)
        data = _shrink_small_values_conditional(
            data,
            beta_shrink,
            shrink_thresh,
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Final safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(data, 0, out=data)

    # --------------------------------------------------------------
    # ✅  Return denoised matrix (dense ndarray, same shape as input)
    # --------------------------------------------------------------
    return data
