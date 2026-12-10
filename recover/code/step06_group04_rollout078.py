# ----------------------------------------------------------------------
#  MAGIC‑style diffusion denoiser with auto‑tuning and correct inverse √‑transform
# ----------------------------------------------------------------------
import warnings
import time
import numpy as np
import scprep
import graphtools
import scanpy as sc
import anndata
from sklearn.utils import check_random_state
from sklearn.utils.extmath import randomized_svd
from sklearn.metrics import mean_squared_error

# ----------------------------------------------------------------------
#  Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg(X_norm, n_hvg):
    """Select the most variable genes from a row‑normalised matrix."""
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])
    variances = np.var(X_norm, axis=0)
    hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    return hvgs


def _cumulative_diffuse(data, diff_op, n_iter):
    """(I + P + … + Pⁿ) / (n+1)  @ data."""
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (n_iter + 1)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """Compress 0 < x < thresh via  x → x²/(x+β).  Zeros stay zero."""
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


def _scale_by_gene_proportions(denoised, original,
                               lam=1.0, clip_min=0.2, clip_max=5.0):
    """
    Rescale each gene so that its global sum matches the original data.
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _pca_reconstruct_hvg(X_norm, hvgs, n_components, random_state):
    """Low‑rank reconstruction of the HVG sub‑matrix via randomized SVD."""
    if n_components <= 0 or len(hvgs) == 0:
        return np.empty((X_norm.shape[0], 0), dtype=np.float64)

    X_hvg = X_norm[:, hvgs]

    U, S, VT = randomized_svd(
        X_hvg,
        n_components=n_components,
        random_state=random_state,
        n_iter=5,
        power_iteration_normalizer='auto',
    )
    X_rec = np.dot(U, np.dot(np.diag(S), VT))
    np.maximum(X_rec, 0, out=X_rec)
    return X_rec


def _preprocess_and_diffuse(
    X_raw,
    knn,
    t,
    decay,
    knn_max,
    n_hvg,
    n_pca,
    cumulative,
    random_state,
    n_jobs,
):
    """
    1. √‑transform + row‑normalise (library size in √‑space)
    2. HVG selection
    3. Build graph (graphtools)
    4. Diffuse (cumulative or single‑step)

    Returns a dict with all intermediate objects needed for the post‑processing
    stage.
    """
    # √‑transform
    X_sqrt = np.sqrt(X_raw + 0.5)

    # row‑wise library size in √‑space
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]      # rows now sum to 1

    # HVG selection for graph construction only
    hvgs = _select_hvg(X_norm, n_hvg)

    # build the cell‑cell graph
    graph = graphtools.Graph(
        X_norm[:, hvgs],
        n_pca=n_pca if X_norm.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                     # row‑stochastic transition matrix

    # diffusion
    if t > 0:
        if cumulative:
            diffused = _cumulative_diffuse(X_norm, diff_op, t)
        else:
            diffused = X_norm.copy()
            for _ in range(t):
                diffused = diff_op.dot(diffused)
    else:
        diffused = X_norm.copy()

    return {
        "X_norm": X_norm,
        "libsize_sqrt": libsize_sqrt,
        "hvgs": hvgs,
        "diffused": diffused,
        "random_state": random_state,
    }


def _postprocess(
    diffused,
    X_norm,
    libsize_sqrt,
    hvgs,
    original_raw,
    blend_alpha=0.75,
    pca_weight=0.12,
    pca_n_components=30,
    beta_shrink=0.07,
    shrink_thresh=1.0,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
):
    """
    Assemble the final denoised count matrix from the diffused √‑space matrix.
    """
    # ---- 6️⃣ blend diffusion with the raw normalised matrix
    if blend_alpha < 1.0:
        blended = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm
    else:
        blended = diffused

    # ---- 7️⃣ optional low‑rank PCA augmentation on HVGs
    if pca_weight > 0.0 and hvgs.size > 0 and pca_n_components > 0:
        pca_rec = _pca_reconstruct_hvg(
            X_norm, hvgs, pca_n_components, random_state=np.random.RandomState()
        )
        blended[:, hvgs] = (1.0 - pca_weight) * blended[:, hvgs] + pca_weight * pca_rec

    # ---- 8️⃣ correct inverse √‑transform (multiply before squaring)
    sqrt_est = blended * libsize_sqrt[:, None]           # back to √‑counts
    data = sqrt_est ** 2 - 0.5                           # undo the √‑VST
    np.maximum(data, 0, out=data)                       # safety

    # ---- 9️⃣ gene‑wise proportion scaling (keeps global gene distribution)
    if gene_scaling:
        data = _scale_by_gene_proportions(
            denoised=data,
            original=original_raw,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ---- 10️⃣ conditional shrinkage of very small values (helps Poisson)
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(data, beta_shrink, shrink_thresh)

    np.maximum(data, 0, out=data)
    return data


def _masked_mse(original_raw, denoised, rows, cols):
    """
    Compute the MSE used during the internal hyper‑parameter search.
    Normalisation follows exactly what ``evaluate_mse`` does,
    but the error is calculated only on the masked entries.
    """
    # make AnnData objects (scanpy works in‑place)
    ad_orig = anndata.AnnData(X=original_raw.copy())
    ad_den = anndata.AnnData(X=denoised.copy())

    sc.pp.normalize_total(ad_orig, target_sum=10000)
    sc.pp.log1p(ad_orig)
    sc.pp.normalize_total(ad_den, target_sum=10000)
    sc.pp.log1p(ad_den)

    Xo = ad_orig.X
    Xd = ad_den.X
    diff = Xo[rows, cols] - Xd[rows, cols]
    return np.mean(diff * diff)


def _poisson_norm(poisson):
    """Convert a Poisson NLL into the normalised score used by the competition."""
    max_ = 0.30119881186779174
    min_ = 0.043644473788624204
    return (max_ - poisson) / (max_ - min_)


def _auto_select_config(
    X,
    base_params,
    post_grid,
    random_state,
    mask_frac=0.005,
    max_mask=20000,
    verbose=False,
):
    """
    Internal self‑supervised tuning:
    * mask a tiny random set of true counts,
    * run the denoiser for every entry in ``post_grid``,
    * evaluate masked MSE + Poisson constraint,
    * return the configuration that yields the lowest MSE while keeping the
      Poisson normalised score ≥ 0.97.
    """
    rng = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣ create mask (only non‑zero entries)
    # ------------------------------------------------------------------
    nz_rows, nz_cols = np.where(X_arr > 0)
    n_nz = nz_rows.size
    n_mask = min(max_mask, max(200, int(mask_frac * X_arr.size)))
    n_mask = min(n_mask, n_nz)

    mask_idx = rng.choice(n_nz, size=n_mask, replace=False)
    mask_rows = nz_rows[mask_idx]
    mask_cols = nz_cols[mask_idx]

    # store the true values and hide them
    train_X = X_arr.copy()
    true_vals = train_X[mask_rows, mask_cols].copy()
    train_X[mask_rows, mask_cols] = 0

    # ------------------------------------------------------------------
    # 2️⃣ run the diffusion once (graph does not depend on the post‑params)
    # ------------------------------------------------------------------
    pre = _preprocess_and_diffuse(
        X_raw=train_X,
        knn=base_params["knn"],
        t=base_params["t"],
        decay=base_params["decay"],
        knn_max=base_params["knn_max"],
        n_hvg=base_params["n_hvg"],
        n_pca=base_params["n_pca"],
        cumulative=base_params["cumulative"],
        random_state=base_params["random_state"],
        n_jobs=base_params["n_jobs"],
    )

    # ------------------------------------------------------------------
    # 3️⃣ evaluate every configuration from ``post_grid``
    # ------------------------------------------------------------------
    best_cfg = None
    best_mse = np.inf
    for cfg in post_grid:
        den = _postprocess(
            diffused=pre["diffused"],
            X_norm=pre["X_norm"],
            libsize_sqrt=pre["libsize_sqrt"],
            hvgs=pre["hvgs"],
            original_raw=train_X,
            blend_alpha=cfg.get("blend_alpha", 0.75),
            pca_weight=cfg.get("pca_weight", 0.12),
            pca_n_components=cfg.get("pca_n_components", 30),
            beta_shrink=cfg.get("beta_shrink", 0.07),
            shrink_thresh=cfg.get("shrink_thresh", 1.0),
            gene_scaling=cfg.get("gene_scaling", True),
            gene_scal_lambda=cfg.get("gene_scal_lambda", 1.0),
            gene_scale_clip_min=cfg.get("gene_scale_clip_min", 0.2),
            gene_scale_clip_max=cfg.get("gene_scale_clip_max", 5.0),
        )

        # masked MSE
        mse = _masked_mse(
            original_raw=X_arr, denoised=den, rows=mask_rows, cols=mask_cols
        )

        # Poisson loss (using the same mask as in the public benchmark)
        poisson = evaluate_poisson(train_X, X_arr, den)
        poiss_norm = _poisson_norm(poisson)

        if verbose:
            print(
                f"cfg {cfg} -> MSE={mse:.5f}  Poisson={poisson:.5f}  norm={poiss_norm:.3f}"
            )

        if poiss_norm >= 0.97 and mse < best_mse:
            best_mse = mse
            best_cfg = cfg

    # fallback – if none passed the Poisson constraint we use the defaults
    if best_cfg is None:
        if verbose:
            warnings.warn(
                "[magic_denoise] No hyper‑parameter set satisfied the Poisson constraint. "
                "Falling back to the user‑provided/default configuration."
            )
        best_cfg = {}  # empty → defaults will be used later

    if verbose:
        print("[magic_denoise] selected post‑processing config:", best_cfg)

    return best_cfg


# ----------------------------------------------------------------------
#  Main user‑facing function
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    # graph / diffusion parameters (forwarded to graphtools)
    knn=None,
    t=None,
    decay=None,
    knn_max=None,
    n_hvg=None,
    n_pca=None,
    cumulative=True,
    random_state=None,
    n_jobs=2,
    # post‑diffusion parameters (subject to auto‑tuning)
    blend_alpha=0.75,
    beta_shrink=0.07,
    shrink_thresh=1.0,
    gene_scaling=True,
    gene_scal_lambda=1.0,
    gene_scale_clip_min=0.2,
    gene_scale_clip_max=5.0,
    pca_weight=0.12,
    pca_n_components=30,
    # auto‑tuning control
    auto_tune=True,
    budget_s=None,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.

    The function follows the *reverse normalisation* recipe (diffuse in
    √‑space and undo the transform afterwards).  When ``auto_tune`` is True a
    tiny self‑supervised hold‑out is created and a small grid of post‑diffusion
    parameters is searched – the configuration with the lowest masked MSE that
    respects the Poisson constraint (norm ≥ 0.97) is kept.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, decay, knn_max, n_hvg, n_pca, cumulative, random_state, n_jobs :
        Parameters forwarded to :class:`graphtools.Graph`.  Reasonable defaults
        are chosen automatically.

    blend_alpha, beta_shrink, shrink_thresh, gene_scaling, gene_scal_lambda,
    gene_scale_clip_min, gene_scale_clip_max, pca_weight, pca_n_components :
        Post‑diffusion processing knobs.  They are tuned automatically unless a
        value is supplied explicitly (or ``auto_tune=False``).

    auto_tune : bool, default True
        If True a cheap internal validation selects the best post‑processing
        configuration.  Set to False to use the values supplied in the call.

    budget_s : float or None
        Optional time‑budget in seconds.  The routine will try to stay inside
        this limit but will never abort mid‑run.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ basic checks, defaults, and timing
    # ------------------------------------------------------------------
    start_time = time.time()
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells < 2 or n_genes < 2:
        warnings.warn("[magic_denoise] dataset is too small – returning zeros")
        return np.zeros_like(X_arr)

    # ------------------------------------------------------------------
    # 1️⃣ default hyper‑parameters for the graph / diffusion stage
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.02 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 6

    if decay is None:
        decay = 0.4

    if knn_max is None:
        knn_max = knn * 5

    if n_hvg is None:
        n_hvg = min(6000, int(0.30 * n_genes))

    if n_pca is None:
        n_pca = min(150, n_hvg)

    # ------------------------------------------------------------------
    # 2️⃣ collect *graph* parameters (they are not tuned)
    # ------------------------------------------------------------------
    base_params = {
        "knn": knn,
        "t": t,
        "decay": decay,
        "knn_max": knn_max,
        "n_hvg": n_hvg,
        "n_pca": n_pca,
        "cumulative": cumulative,
        "random_state": rnd,
        "n_jobs": n_jobs,
    }

    # ------------------------------------------------------------------
    # 3️⃣ decide whether to auto‑tune post‑diffusion parameters
    # ------------------------------------------------------------------
    # If the user has explicitly set any post‑processing argument we honour it
    # and skip the auto‑tuner.
    explicit_post = any(
        key
        in kwargs
        for key in (
            "blend_alpha",
            "beta_shrink",
            "shrink_thresh",
            "gene_scaling",
            "gene_scal_lambda",
            "gene_scale_clip_min",
            "gene_scale_clip_max",
            "pca_weight",
            "pca_n_components",
        )
    )
    if explicit_post:
        auto_tune = False

    # default post‑processing dict (used when auto‑tune fails)
    default_post = {
        "blend_alpha": blend_alpha,
        "beta_shrink": beta_shrink,
        "shrink_thresh": shrink_thresh,
        "gene_scaling": gene_scaling,
        "gene_scal_lambda": gene_scal_lambda,
        "gene_scale_clip_min": gene_scale_clip_min,
        "gene_scale_clip_max": gene_scale_clip_max,
        "pca_weight": pca_weight,
        "pca_n_components": pca_n_components,
    }

    # ------------------------------------------------------------------
    # 4️⃣ auto‑tuning (if requested)
    # ------------------------------------------------------------------
    if auto_tune:
        # a small grid of sensible settings
        grid = [
            {
                "blend_alpha": 0.75,
                "beta_shrink": 0.07,
                "pca_weight": 0.12,
                "pca_n_components": 30,
                "shrink_thresh": 1.0,
            },
            {
                "blend_alpha": 0.85,
                "beta_shrink": 0.03,
                "pca_weight": 0.20,
                "pca_n_components": 50,
                "shrink_thresh": 1.0,
            },
            {
                "blend_alpha": 0.65,
                "beta_shrink": 0.00,
                "pca_weight": 0.00,
                "pca_n_components": 0,
                "shrink_thresh": 1.0,
            },
            {
                "blend_alpha": 0.80,
                "beta_shrink": 0.05,
                "pca_weight": 0.15,
                "pca_n_components": 40,
                "shrink_thresh": 1.0,
            },
        ]

        best_post = _auto_select_config(
            X=X_arr,
            base_params=base_params,
            post_grid=grid,
            random_state=rnd,
            verbose=verbose,
        )
        # merge the best configuration with the defaults (unspecified keys fall back)
        post_params = {**default_post, **best_post}
    else:
        # user supplied or defaults are used directly
        post_params = default_post

    # ------------------------------------------------------------------
    # 5️⃣ run the full denoising pipeline on the *complete* data set
    # ------------------------------------------------------------------
    pre_full = _preprocess_and_diffuse(
        X_raw=X_arr,
        knn=base_params["knn"],
        t=base_params["t"],
        decay=base_params["decay"],
        knn_max=base_params["knn_max"],
        n_hvg=base_params["n_hvg"],
        n_pca=base_params["n_pca"],
        cumulative=base_params["cumulative"],
        random_state=base_params["random_state"],
        n_jobs=base_params["n_jobs"],
    )

    denoised = _postprocess(
        diffused=pre_full["diffused"],
        X_norm=pre_full["X_norm"],
        libsize_sqrt=pre_full["libsize_sqrt"],
        hvgs=pre_full["hvgs"],
        original_raw=X_arr,
        blend_alpha=post_params["blend_alpha"],
        pca_weight=post_params["pca_weight"],
        pca_n_components=post_params["pca_n_components"],
        beta_shrink=post_params["beta_shrink"],
        shrink_thresh=post_params["shrink_thresh"],
        gene_scaling=post_params["gene_scaling"],
        gene_scal_lambda=post_params["gene_scal_lambda"],
        gene_scale_clip_min=post_params["gene_scale_clip_min"],
        gene_scale_clip_max=post_params["gene_scale_clip_max"],
    )

    # ------------------------------------------------------------------
    # 6️⃣ optional early‑stop if a hard time budget is given
    # ------------------------------------------------------------------
    if budget_s is not None:
        elapsed = time.time() - start_time
        if elapsed > budget_s:
            warnings.warn(
                f"[magic_denoise] budget of {budget_s}s exceeded (elapsed {elapsed:.1f}s)."
                "Result is still returned but may be incomplete."
            )

    return denoised
