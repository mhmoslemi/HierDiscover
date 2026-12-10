# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style diffusion denoiser with light auto‑tuning
# ----------------------------------------------------------------------
import warnings
import numpy as np
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd

# ----------------------------------------------------------------------
#  Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """
    Select highly‑variable genes (HVGs) on a row‑normalised √‑space matrix.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Normalised data (rows sum to one).
    n_hvg : int or None
        Number of HVGs to keep; ``None`` or non‑positive → keep all.

    Returns
    -------
    hvgs : np.ndarray of int
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # use simple variance ranking (fast, solid for √‑space)
    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _cumulative_diffuse(data, diff_op, n_iter):
    """
    Compute the cumulative‑average diffusion:
        (I + P + … + Pⁿ) / (n+1) @ data
    """
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (n_iter + 1)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress entries 0 < x < `thresh` by   x → x²/(x+β) .
    Zero stays zero.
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
    """Scale every row so its sum equals the corresponding target."""
    cur = matrix.sum(axis=1)
    scale = np.divide(target_row_sums, cur + eps,
                      out=np.ones_like(target_row_sums), where=cur > eps)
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
        power_iteration_normalizer="auto",
    )
    # (U * S) @ VT  –  shape (cells, hvgs)
    X_rec = (U * S) @ VT
    np.maximum(X_rec, 0, out=X_rec)   # enforce non‑negativity
    return X_rec


def _lognorm_transform(X, target_sum=10000.0):
    """
    Perform the exact normalisation + log1p that is used in the public
    ``evaluate_mse`` helper.
    """
    row_sums = X.sum(axis=1)
    # avoid division by zero – rows with sum 0 stay zero
    scale = np.divide(target_sum, row_sums,
                      out=np.ones_like(row_sums), where=row_sums != 0)
    X_scaled = X * scale[:, None]
    np.log1p(X_scaled, out=X_scaled)
    return X_scaled


def _mask_entries(X, mask_frac, random_state):
    """
    Randomly hide a small fraction of the *non‑zero* entries.
    Returns a copy of X with the selected entries set to 0 and a boolean mask.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    nz_i, nz_j = np.nonzero(X)
    nnz = nz_i.size
    if nnz == 0:
        mask = np.zeros_like(X, dtype=bool)
        return X.copy(), mask

    n_mask = max(1, int(nnz * mask_frac))
    chosen = random_state.choice(nnz, size=n_mask, replace=False)
    mask = np.zeros_like(X, dtype=bool)
    mask[nz_i[chosen], nz_j[chosen]] = True

    X_masked = X.copy()
    X_masked[mask] = 0.0
    return X_masked, mask


# ----------------------------------------------------------------------
#  Core denoising routine (no hyper‑parameter search)
# ----------------------------------------------------------------------


def _denoise_from_norm(
    X_norm,
    libsize_sqrt,
    diff_op,
    hvgs,
    original_X,
    config,
    rnd,
):
    """
    Perform the full diffusion + post‑processing pipeline starting from a
    row‑normalised √‑space matrix ``X_norm``.
    ``config`` contains all non‑graph hyper‑parameters.
    """
    # --------------------------------------------------------------
    # 1️⃣  Diffusion
    # --------------------------------------------------------------
    t = config.get("t", 5)
    if t > 0:
        if config.get("cumulative", True):
            diffused = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_norm.copy()

    # --------------------------------------------------------------
    # 2️⃣  Blend with the raw normalised matrix
    # --------------------------------------------------------------
    blend_alpha = config.get("blend_alpha", 0.7)
    if blend_alpha < 1.0:
        blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm
    else:
        blended = diffused

    # --------------------------------------------------------------
    # 3️⃣  Optional low‑rank PCA augmentation on HVGs
    # --------------------------------------------------------------
    pca_weight = config.get("pca_weight", 0.25)
    if pca_weight > 0.0 and hvgs.size > 0:
        n_comp = config.get("pca_n_components", 50)
        max_possible = min(blended.shape[0] - 1, hvgs.size - 1)
        n_comp = min(n_comp, max_possible)
        if n_comp > 0:
            pca_rec = _pca_reconstruct_hvg(
                X_norm, hvgs, n_comp, random_state=rnd
            )
            blended[:, hvgs] = (
                (1.0 - pca_weight) * blended[:, hvgs] + pca_weight * pca_rec
            )

    # --------------------------------------------------------------
    # 4️⃣  Inverse √‑transform → count‑like space and re‑apply library size
    # --------------------------------------------------------------
    data = np.square(blended)                     # (√‑space)²
    data = data * libsize_sqrt[:, None]           # restore per‑cell library size

    # --------------------------------------------------------------
    # 5️⃣  Gene‑wise proportion scaling (keeps global gene distribution)
    # --------------------------------------------------------------
    if config.get("gene_scaling", True):
        data = _scale_by_gene_proportions(
            denoised=data,
            original=original_X,
            lam=config.get("gene_scal_lambda", 1.0),
            clip_min=config.get("gene_scale_clip_min", 0.25),
            clip_max=config.get("gene_scale_clip_max", 4.0),
        )

    # --------------------------------------------------------------
    # 6️⃣  Per‑cell library re‑scaling (rows → original sums)
    # --------------------------------------------------------------
    if config.get("per_cell_scaling", True):
        target_row_sums = original_X.sum(axis=1).astype(np.float64)
        data = _scale_rows_to_target(
            matrix=data,
            target_row_sums=target_row_sums,
            clip_min=config.get("cell_scal_clip_min", 0.5),
            clip_max=config.get("cell_scal_clip_max", 2.0),
        )

    # --------------------------------------------------------------
    # 7️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # --------------------------------------------------------------
    beta_shrink = config.get("beta_shrink", 0.0)
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta_shrink, config.get("shrink_thresh", 0.5)
        )

    # --------------------------------------------------------------
    # 8️⃣  Numerical safety
    # --------------------------------------------------------------
    np.maximum(data, 0, out=data)

    return data


# ----------------------------------------------------------------------
#  Public API – performs optional light auto‑tuning
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # ---------- graph construction ----------
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    n_hvg=None,
    random_state=None,
    n_jobs=2,
    # ---------- post‑processing ----------
    blend_alpha=0.70,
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
    beta_shrink=0.10,
    shrink_thresh=0.5,
    # ---------- tuning ----------
    tune=True,
    mask_frac=0.001,
    verbose=False,
    **kwargs,
):
    """
    Enhanced MAGIC‑style diffusion denoiser.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, n_hvg, random_state, n_jobs :
        Passed to :class:`graphtools.Graph`. Reasonable defaults are chosen.

    blend_alpha, cumulative, gene_scaling, gene_scal_lambda,
    gene_scale_clip_min, gene_scale_clip_max, pca_weight,
    pca_n_components, per_cell_scaling, cell_scal_clip_min,
    cell_scal_clip_max, beta_shrink, shrink_thresh :
        Post‑processing hyper‑parameters (identical to the original
        implementation).

    tune : bool, default True
        If ``True`` a very cheap internal cross‑validation (masking ~0.1 % of
        non‑zero entries) is performed to pick a set of the above
        post‑processing parameters that minimises the held‑out MSE.

    mask_frac : float, default 0.001
        Fraction of non‑zero entries used for the internal mask when
        ``tune=True`` (must be small to avoid biasing the graph).

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float non‑negative denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks & preparation
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # dense numeric view – scanpy / graphtools both accept dense ndarrays
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising transformation + per‑cell normalisation
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0                     # safety
    X_norm = X_sqrt / libsize_sqrt[:, None]

    # ------------------------------------------------------------------
    # 2️⃣  HVG selection (used for graph construction only)
    # ------------------------------------------------------------------
    if n_hvg is None:
        n_hvg = min(6000, int(0.35 * n_genes))

    hvgs = _select_hvg(X_norm, n_hvg)

    # ------------------------------------------------------------------
    # 3️⃣  Build the cell‑cell diffusion operator once (independent of
    #        later post‑processing choices)
    # ------------------------------------------------------------------
    if n_pca is None:
        n_pca = min(150, hvgs.size)

    # guard against pathological inputs
    knn = max(15, int(0.02 * n_cells)) if knn is None else knn
    knn = min(knn, n_cells - 1)
    decay = 0.30 if decay is None else decay
    knn_max = knn * 5 if knn_max is None else knn_max

    if verbose:
        print("[magic_denoise] graph params – knn:", knn,
              "decay:", decay, "n_pca:", n_pca, "n_hvg:", hvgs.size)

    graph = graphtools.Graph(
        X_norm[:, hvgs],
        n_pca=n_pca if X_norm[:, hvgs].shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                                 # (cells × cells)

    # ------------------------------------------------------------------
    # 4️⃣  If requested, perform a tiny internal hyper‑parameter search.
    # ------------------------------------------------------------------
    # Gather a baseline post‑processing dictionary – values coming from the
    # function signature (or the user‑provided overrides via **kwargs).
    base_cfg = {
        "t": 5 if t is None else t,
        "blend_alpha": blend_alpha,
        "cumulative": cumulative,
        "beta_shrink": beta_shrink,
        "shrink_thresh": shrink_thresh,
        "gene_scaling": gene_scaling,
        "gene_scal_lambda": gene_scal_lambda,
        "gene_scale_clip_min": gene_scale_clip_min,
        "gene_scale_clip_max": gene_scale_clip_max,
        "pca_weight": pca_weight,
        "pca_n_components": pca_n_components,
        "per_cell_scaling": per_cell_scaling,
        "cell_scal_clip_min": cell_scal_clip_min,
        "cell_scal_clip_max": cell_scal_clip_max,
    }

    # Candidate tweaks – each dict only contains the parameters we wish
    # to deviate from the baseline.
    candidate_overrides = [
        {},                                                                      # baseline
        {"t": 4, "blend_alpha": 0.6, "beta_shrink": 0.05},
        {"t": 6, "blend_alpha": 0.8, "beta_shrink": 0.0},
        {"t": 5, "blend_alpha": 0.5, "gene_scaling": False},
        {"t": 5, "blend_alpha": 0.7, "pca_weight": 0.5, "pca_n_components": 80},
        {"t": 5, "blend_alpha": 0.7, "beta_shrink": 0.0, "shrink_thresh": 0.3},
        {"t": 5, "blend_alpha": 0.75, "cumulative": False},
    ]

    # ------------------------------------------------------------------
    # 4a️⃣  Create a tiny mask (only used for tuning)
    # ------------------------------------------------------------------
    if tune:
        X_masked, holdout_mask = _mask_entries(X_arr, mask_frac, rnd)
        X_masked_sqrt = np.sqrt(X_masked + 0.5)
        libsize_masked_sqrt = X_masked_sqrt.sum(axis=1)
        libsize_masked_sqrt[libsize_masked_sqrt == 0] = 1.0
        X_masked_norm = X_masked_sqrt / libsize_masked_sqrt[:, None]

        best_cfg = None
        best_score = np.inf

        if verbose:
            n_hold = holdout_mask.sum()
            print(f"[magic_denoise] hyper‑parameter search on {n_hold} masked entries")

        # ------------------------------------------------------------------
        # 4b️⃣  Loop over candidates, compute denoised matrix, evaluate MSE
        # ------------------------------------------------------------------
        for i, over in enumerate(candidate_overrides):
            cfg = base_cfg.copy()
            cfg.update(over)                     # apply overrides

            den = _denoise_from_norm(
                X_norm=X_masked_norm,
                libsize_sqrt=libsize_sqrt,       # we keep original library size for the inverse step
                diff_op=diff_op,
                hvgs=hvgs,
                original_X=X_arr,
                config=cfg,
                rnd=rnd,
            )

            # evaluate MSE only on the held‑out entries (after the exact
            # log‑normalisation used by the public scorer)
            orig_log = _lognorm_transform(X_arr)
            den_log = _lognorm_transform(den)
            mse_masked = ((orig_log - den_log)[holdout_mask] ** 2).mean()

            if verbose:
                print(
                    f"[magic_denoise] candidate {i + 1}/{len(candidate_overrides)} – "
                    f"masked MSE = {mse_masked:.6f}"
                )
            if mse_masked < best_score:
                best_score = mse_masked
                best_cfg = cfg

        # ------------------------------------------------------------------
        # 4c️⃣  Use the best configuration for the final run on the full data
        # ------------------------------------------------------------------
        if best_cfg is None:
            # fallback – should never happen
            best_cfg = base_cfg
        if verbose:
            print("[magic_denoise] selected config:", best_cfg)
    else:
        # no tuning – just use the supplied / default configuration
        best_cfg = base_cfg
        if verbose:
            print("[magic_denoise] tuning disabled – using config:", best_cfg)

    # ------------------------------------------------------------------
    # 5️⃣  Final denoising on the *original* full matrix
    # ------------------------------------------------------------------
    denoised = _denoise_from_norm(
        X_norm=X_norm,
        libsize_sqrt=libsize_sqrt,
        diff_op=diff_op,
        hvgs=hvgs,
        original_X=X_arr,
        config=best_cfg,
        rnd=rnd,
    )
    return denoised
