# ----------------------------------------------------------------------
#  Updated MAGIC‑style denoiser with log‑diffusion, NMF and flexible mixing
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd
from sklearn.decomposition import NMF

# ----------------------------------------------------------------------
#  Helper functions (all top‑level – no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """Return column indices of the most variable genes."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute (I + P + … + Pⁿ) / (n+1) @ data   (cumulative average diffusion).
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (n_iter + 1)


def _apply_diffusion(data, diff_op, n_iter, cumulative):
    """Apply diffusion either as a cumulative average or as a plain t‑step."""
    if n_iter <= 0:
        return data
    if cumulative:
        return _cumulative_diffuse(data, diff_op, n_iter)
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
    return cur


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """Compress entries 0 < x < `thresh` by   x → x²/(x+β)."""
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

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
    """Scale each row so that its sum equals the corresponding target value."""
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


def _nmf_reconstruct_hvg(X_norm, hvgs, n_components, random_state):
    """Non‑negative matrix factorisation on the HVG sub‑matrix."""
    if n_components <= 0 or hvgs.size == 0:
        return np.empty((X_norm.shape[0], 0), dtype=np.float64)

    X_hvg = X_norm[:, hvgs]
    model = NMF(
        n_components=n_components,
        init='nndsvda',
        random_state=random_state,
        max_iter=300,
        tol=1e-4,
    )
    W = model.fit_transform(X_hvg)          # (cells × n_components)
    H = model.components_                     # (n_components × hvgs)
    X_rec = np.dot(W, H)                     # (cells × hvgs)
    np.maximum(X_rec, 0, out=X_rec)
    return X_rec


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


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
    beta_shrink=0.12,
    shrink_thresh=0.4,
    blend_alpha=0.7,
    cumulative=True,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.25,
    gene_scale_clip_max=4.0,
    pca_weight=0.25,
    pca_n_components=50,
    per_cell_scaling=True,
    cell_scal_clip_min=0.5,
    cell_scal_clip_max=2.0,
    # ----- new knobs ----------------------------------------------------
    use_log=True,               # enable second diffusion in log‑space
    log_weight=0.30,            # contribution of the log‑space component
    sqrt_weight=0.50,           # contribution of the √‑space component
    nmf_weight=0.00,            # contribution of NMF (set >0 to enable)
    nmf_n_components=30,        # rank of the NMF on HVGs
    # --------------------------------------------------------------------
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style diffusion denoiser.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix.
    knn, t, n_pca, decay, knn_max, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`. Reasonable defaults are chosen.
    n_hvg : int or None
        Number of highly‑variable genes for graph construction.
    beta_shrink, shrink_thresh :
        Parameters for the conditional small‑value shrinkage.
    blend_alpha : float in [0, 1]
        Weight of the diffused matrix when blended with the raw normalised one.
    cumulative : bool, default True
        Use cumulative‑average diffusion (`True`) or a single‑step diffusion
        (`False`).
    gene_scaling, gene_scal_lambda, gene_scale_clip_min, gene_scale_clip_max :
        Gene‑wise proportion scaling options.
    pca_weight, pca_n_components :
        Fraction and rank of the PCA‑based low‑rank augmentation.
    per_cell_scaling, cell_scal_clip_min, cell_scal_clip_max :
        Per‑cell library‑size re‑scaling options.
    use_log, log_weight, sqrt_weight, nmf_weight, nmf_n_components :
        New hyper‑parameters (see table above).
    verbose : bool, default ``False``
        Print progress information when set.
    **kwargs :
        Ignored – kept for backward compatibility.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float non‑negative denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic sanity checks and defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)   # dense view
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------- hyper‑parameter defaults --------------------
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 5

    if decay is None:
        decay = 0.30

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(6000, int(0.35 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    # sanity checks for weights
    if not (0.0 <= blend_alpha <= 1.0):
        raise ValueError("blend_alpha must be between 0 and 1")
    if not (0.0 <= pca_weight <= 1.0):
        raise ValueError("pca_weight must be between 0 and 1")
    if sqrt_weight < 0 or log_weight < 0 or nmf_weight < 0:
        raise ValueError("Component weights must be non‑negative")
    if pca_n_components < 0 or nmf_n_components < 0:
        raise ValueError("Component ranks must be non‑negative")

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] knn:", knn, "t:", t, "decay:", decay,
              "n_hvg:", n_hvg, "n_pca:", n_pca)
        print("[magic_denoise] component weights – sqrt:",
              sqrt_weight, "log:", log_weight, "nmf:", nmf_weight)

    # --------------------------------------------------------------
    # 1️⃣  Square‑root variance‑stabilisation
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)                # √(x + 0.5)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows sum to 1)
    # --------------------------------------------------------------
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]      # √‑normalised matrix

    # --------------------------------------------------------------
    # 3️⃣  Original raw library sizes (needed later)
    # --------------------------------------------------------------
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # --------------------------------------------------------------
    # 4️⃣  HVG selection (graph construction only)
    # --------------------------------------------------------------
    hvgs = _select_hvg(X_norm, n_hvg)
    if verbose:
        print("[magic_denoise] selected", hvgs.size, "HVGs for the graph")

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 5️⃣  Build cell‑cell graph (graphtools)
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix

    # ==============================================================
    # 6️⃣  √‑space diffusion (core MAGIC pipeline)
    # ==============================================================

    # diffused √‑matrix
    diffused_sqrt = _apply_diffusion(X_norm, diff_op, t, cumulative)

    # blend with raw normalised √‑matrix
    if blend_alpha < 1.0:
        blended_sqrt = blend_alpha * diffused_sqrt + (1.0 - blend_alpha) * X_norm
    else:
        blended_sqrt = diffused_sqrt

    # optional PCA augmentation (still in √‑space)
    if pca_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended_sqrt.shape[0] - 1, hvgs.size - 1)
        n_comp = min(pca_n_components, max_possible)
        if n_comp > 0:
            if verbose:
                print("[magic_denoise] PCA reconstruction on",
                      hvgs.size, "HVGs with", n_comp, "components")
            pca_rec = _pca_reconstruct_hvg(X_norm, hvgs, n_comp, rnd)
            blended_sqrt[:, hvgs] = ((1.0 - pca_weight) * blended_sqrt[:, hvgs] +
                                    pca_weight * pca_rec)

    # invert √‑transform → count‑like (still on the raw‑count scale)
    den_sqrt = np.square(blended_sqrt) * libsize_sqrt[:, None]

    # ==============================================================
    # 7️⃣  LOG‑SPACE diffusion (optional but cheap)
    # ==============================================================

    den_log = None
    if use_log:
        # proportion per cell (rows sum to 1) → log1p
        X_prop = X_arr / libsize_raw[:, None]
        X_log_norm = np.log1p(X_prop)

        diffused_log = _apply_diffusion(X_log_norm, diff_op, t, cumulative)

        # blend with raw log‑normalised matrix (same blend_alpha)
        if blend_alpha < 1.0:
            blended_log = blend_alpha * diffused_log + (1.0 - blend_alpha) * X_log_norm
        else:
            blended_log = diffused_log

        # invert log‑transform → back to proportions → counts
        exp_log = np.expm1(blended_log)                     # ≈ proportion
        np.maximum(exp_log, 0, out=exp_log)                # safety
        row_sum = exp_log.sum(axis=1, keepdims=True)
        scale = libsize_raw[:, None] / (row_sum + 1e-12)    # restore original library
        den_log = exp_log * scale
        if verbose:
            print("[magic_denoise] log‑space diffusion finished")

    # ==============================================================
    # 8️⃣  NMF low‑rank augmentation (optional)
    # ==============================================================

    den_nmf = None
    if nmf_weight > 0.0 and hvgs.size > 0:
        max_possible = min(blended_sqrt.shape[0] - 1, hvgs.size - 1)
        n_comp_nmf = min(nmf_n_components, max_possible)
        if n_comp_nmf > 0:
            if verbose:
                print("[magic_denoise] NMF reconstruction on",
                      hvgs.size, "HVGs with", n_comp_nmf, "components")
            nmf_rec_hvg = _nmf_reconstruct_hvg(X_norm, hvgs,
                                               n_comp_nmf, rnd)
            # embed back into full matrix (genes not in hvgs stay zero)
            nmf_full = np.zeros_like(X_arr, dtype=np.float64)
            nmf_full[:, hvgs] = nmf_rec_hvg
            # invert √‑transform
            den_nmf = np.square(nmf_full) * libsize_sqrt[:, None]
        else:
            if verbose:
                print("[magic_denoise] skipped NMF (n_comp=0)")

    # ==============================================================
    # 9️⃣  Weighted mixture of the three (sqrt, log, nmf) + raw baseline
    # ==============================================================

    # Make sure the component weights sum to ≤ 1.0
    total_w = sqrt_weight + (log_weight if use_log else 0.0) + (nmf_weight if nmf_weight > 0 else 0.0)
    if total_w > 1.0:
        # Normalise to keep the mixture a convex combination
        sqrt_weight /= total_w
        log_weight   /= total_w
        nmf_weight   /= total_w
        raw_weight = 0.0
    else:
        raw_weight = 1.0 - total_w

    if verbose:
        print("[magic_denoise] final mixing weights – sqrt:",
              sqrt_weight, "log:", log_weight, "nmf:", nmf_weight,
              "raw:", raw_weight)

    final = np.zeros_like(X_arr, dtype=np.float64)

    if raw_weight > 0:
        final += raw_weight * X_arr.astype(np.float64)

    if sqrt_weight > 0:
        final += sqrt_weight * den_sqrt

    if use_log and log_weight > 0 and den_log is not None:
        final += log_weight * den_log

    if nmf_weight > 0 and den_nmf is not None:
        final += nmf_weight * den_nmf

    # --------------------------------------------------------------
    # 1️⃣0️⃣  Gene‑wise proportion scaling (keeps global gene distribution)
    # --------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_denoise] applying gene‑wise proportion scaling")
        final = _scale_by_gene_proportions(
            denoised=final,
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
            print("[magic_denoise] applying per‑cell library re‑scaling")
        final = _scale_rows_to_target(
            matrix=final,
            target_row_sums=libsize_raw,
            clip_min=cell_scal_clip_min,
            clip_max=cell_scal_clip_max,
        )

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        if verbose:
            print("[magic_denoise] applying conditional shrinkage "
                  f"(β={beta_shrink}, thresh={shrink_thresh})")
        final = _shrink_small_values_conditional(final, beta_shrink, shrink_thresh)

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Numerical safety – enforce non‑negativity
    # --------------------------------------------------------------
    np.maximum(final, 0, out=final)

    return final
