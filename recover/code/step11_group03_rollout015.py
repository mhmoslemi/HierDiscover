# --------------------------------------------------------------
#  Imports (allowed libraries only)
# --------------------------------------------------------------
import warnings
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import anndata as ad
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------------------
#  Helper functions – all top‑level as required
# --------------------------------------------------------------

def _select_hvg_dispersion(X_norm, n_hvg):
    """
    Return column indices of the most “dispersion‑high” genes.
    Dispersion = variance / mean (with a small offset to avoid division by zero).
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # compute mean and variance per gene (axis=0 = cells)
    gene_mean = X_norm.mean(axis=0)
    gene_var = X_norm.var(axis=0)

    # avoid division by zero – add a tiny constant
    dispersion = gene_var / (gene_mean + 1e-12)

    # pick the top‑n_hvg by dispersion
    hvgs = np.argpartition(-dispersion, n_hvg - 1)[:n_hvg]
    return hvgs


def _cumulative_diffuse(data, diff_op, n_iter):
    """Cumulative‑average diffusion (I + P + … + Pⁿ)/(n+1) @ data."""
    accum = data.copy()
    cur = data
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        accum += cur
    return accum / (n_iter + 1)


def _iterative_diffuse(data, diff_op, n_iter):
    """Simple Pⁿ diffusion (no averaging)."""
    out = data.copy()
    for _ in range(n_iter):
        out = diff_op.dot(out)
    return out


def _multi_scale_diffuse(
    data,
    diff_op,
    t_small,
    t_large,
    weights,
    cumulative=True,
):
    """
    Convex combination of a short‑range diffusion,
    a long‑range diffusion and the raw matrix.
    """
    w_small, w_large, w_raw = weights
    total = w_small + w_large + w_raw
    if total == 0:
        raise ValueError("At least one multi‑scale weight must be > 0")
    w_small, w_large, w_raw = w_small / total, w_large / total, w_raw / total

    if cumulative:
        diff_small = _cumulative_diffuse(data, diff_op, t_small)
        diff_large = _cumulative_diffuse(data, diff_op, t_large)
    else:
        diff_small = _iterative_diffuse(data, diff_op, t_small)
        diff_large = _iterative_diffuse(data, diff_op, t_large)

    return w_small * diff_small + w_large * diff_large + w_raw * data


def _low_rank_approx(X_norm, n_components, random_state):
    """
    Low‑rank reconstruction of a row‑stochastic matrix using truncated SVD.
    The result is forced back to a stochastic matrix (rows sum to 1).
    """
    if n_components is None or n_components <= 0 or n_components >= min(X_norm.shape):
        return X_norm.copy(), 0.0
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    low = svd.fit_transform(X_norm)                # (n_cells, n_components)
    X_approx = svd.inverse_transform(low)          # (n_cells, n_genes)
    np.maximum(X_approx, 0, out=X_approx)          # clip negatives
    row_sum = X_approx.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    X_approx /= row_sum[:, None]                   # re‑normalise rows
    return X_approx, svd.explained_variance_ratio_.sum()


def _scale_by_gene_proportions(
    denoised,
    original,
    lam=0.5,
    clip_min=0.5,
    clip_max=2.0,
):
    """
    Rescale each gene so that its global proportion matches the original
    data.  The default parameters are tighter than the original MAGIC defaults
    (which helps the Poisson loss while keeping MSE low).
    """
    orig_gene_sum = original.sum(axis=0).astype(np.float64)
    den_gene_sum = denoised.sum(axis=0).astype(np.float64)

    scale = (orig_gene_sum + lam) / (den_gene_sum + lam)
    np.clip(scale, clip_min, clip_max, out=scale)

    denoised *= scale
    return denoised


def _shrink_small_values_masked(X, mask_original_zero, beta=0.02, thresh=0.6):
    """
    Conditional shrinkage **only** for entries that were zero in the original
    count matrix.  For 0 < x < `thresh` we apply
        x → x² / (x + β)
    Zero stays zero.  This aggressively pushes spurious positive values
    (coming from diffusion) back toward zero, which is crucial for a good
    Poisson loss.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    # mask of entries that need shrinking
    shrink_mask = mask_original_zero & (X > 0) & (X < thresh)

    # apply the shrink mapping
    x_small = X[shrink_mask]
    X[shrink_mask] = (x_small * x_small) / (x_small + beta)

    # all other entries (including original non‑zeros) stay unchanged
    return X


def _determine_svd_alpha(var_explained, min_alpha=0.1, max_alpha=0.9):
    """
    Adaptive weighting for the diffusion vs. low‑rank blend.
    ``var_explained`` is the cumulative variance explained by the low‑rank
    approximation (0 ≤ var_explained ≤ 1).  When the data are highly
    low‑dimensional we want to rely more on the low‑rank component
    (small ``svd_alpha``).  Conversely, for noisy data we favour the
    diffusion (large ``svd_alpha``).
    """
    svd_alpha = 1.0 - var_explained
    return np.clip(svd_alpha, min_alpha, max_alpha)


def _normalize_log_counts(arr):
    """
    Scanpy‑style total‑count normalisation (target_sum=10 000) followed by
    log1p.  Returns a dense ``float64`` array of the same shape.
    """
    arr = np.asarray(arr, dtype=np.float64, copy=False)
    row_sum = arr.sum(axis=1)
    row_sum[row_sum == 0] = 1.0
    normalized = arr / row_sum[:, None] * 10000.0
    np.log1p(normalized, out=normalized)
    return normalized


# --------------------------------------------------------------
#  Core denoising routine (single set of parameters)
# --------------------------------------------------------------

def _magic_core(
    X_arr,
    params,
    random_state,
):
    """
    Executes the full MAGIC pipeline for a *given* set of parameters.
    Returns a dense (n_cells, n_genes) array.
    """
    # ------------------------------------------------------------------
    #  unpack parameters (fallback to None → defaults later)
    # ------------------------------------------------------------------
    knn = params.get("knn")
    t = params.get("t")
    n_pca = params.get("n_pca")
    decay = params.get("decay")
    knn_max = params.get("knn_max")
    n_hvg = params.get("n_hvg")
    svd_components = params.get("svd_components")
    svd_alpha = params.get("svd_alpha")
    multi_scale_weights = params.get("multi_scale_weights", (0.3, 0.5, 0.2))
    t_small = params.get("t_small")
    cumulative = params.get("cumulative", True)
    inverse_transform = params.get("inverse_transform", "raw")
    blend_alpha = params.get("blend_alpha", 1.0)
    beta_shrink = params.get("beta_shrink", 0.02)
    shrink_thresh = params.get("shrink_thresh", 0.6)
    gene_scaling = params.get("gene_scaling", True)
    gene_scal_lambda = params.get("gene_scal_lambda", 0.5)
    gene_scale_clip_min = params.get("gene_scale_clip_min", 0.5)
    gene_scale_clip_max = params.get("gene_scale_clip_max", 2.0)
    verbose = params.get("verbose", False)
    n_jobs = params.get("n_jobs", 2)

    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    #  defaults for parameters that were not supplied
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(30, int(0.03 * n_cells))
    knn = min(knn, n_cells - 1)

    if t is None:
        t = 4
    if decay is None:
        decay = 0.2
    if knn_max is None:
        knn_max = knn * 5
    if n_pca is None:
        n_pca = min(50, n_genes)

    # ------------------------------------------------------------------
    #  HVG default (≈ 20 % of genes, capped at 2000)
    # ------------------------------------------------------------------
    if n_hvg is None:
        n_hvg = min(2000, max(200, int(0.2 * n_genes)))

    # ------------------------------------------------------------------
    #  1️⃣ √‑variance‑stabilising transform (Anscombe)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # 2️⃣ Row‑stochastic normalisation in √‑space
    libsize_sqrt = X_sqrt.sum(axis=1)
    libsize_sqrt[libsize_sqrt == 0] = 1.0
    X_norm = X_sqrt / libsize_sqrt[:, None]               # rows sum to 1

    # keep raw library size for the inverse transform
    libsize_raw = X_arr.sum(axis=1).astype(np.float64)
    libsize_raw[libsize_raw == 0] = 1.0

    # ------------------------------------------------------------------
    #  3️⃣ HVG selection (dispersion‑based) – used only for graph construction
    # ------------------------------------------------------------------
    hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    if verbose:
        print("[magic_core] HVG count:", hvgs.size)
    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    #  4️⃣ Build cell‑cell graph (graphtools)
    # ------------------------------------------------------------------
    # Graphtools accepts either an int seed or a RandomState; we provide an
    # integer for reproducibility.
    seed = (
        int(random_state) if isinstance(random_state, (int, np.integer))
        else int(random_state.randint(2**31 - 1))
    )
    graph = graphtools.Graph(
        X_graph,
        n_pca=n_pca if X_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=seed,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op   # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    #  5️⃣ Multi‑scale diffusion
    # ------------------------------------------------------------------
    if t > 0:
        if t_small is None:
            t_small = max(1, t // 2)
        diffused = _multi_scale_diffuse(
            data=X_norm,
            diff_op=diff_op,
            t_small=t_small,
            t_large=t,
            weights=multi_scale_weights,
            cumulative=cumulative,
        )
    else:
        diffused = X_norm.copy()

    # ------------------------------------------------------------------
    #  6️⃣ Low‑rank (SVD) approximation + adaptive blend
    # ------------------------------------------------------------------
    if svd_components is None:
        svd_components = max(10, min(80, int(0.04 * n_genes)))
    X_lr, var_explained = _low_rank_approx(X_norm, svd_components, random_state)

    if svd_alpha is None:
        svd_alpha = _determine_svd_alpha(var_explained)
        if verbose:
            print(
                f"[magic_core] adaptive svd_alpha={svd_alpha:.3f} "
                f"(var_explained={var_explained:.3f})"
            )
    # Blend diffusion with low‑rank reconstruction
    if svd_alpha < 1.0:
        diffused = svd_alpha * diffused + (1.0 - svd_alpha) * X_lr

    # ------------------------------------------------------------------
    #  7️⃣ Optional extra blending with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        if verbose:
            print("[magic_core] extra blending with raw (α={})".format(blend_alpha))
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    #  8️⃣ Inverse √‑transform & re‑introduction of library size
    # ------------------------------------------------------------------
    data = np.square(diffused)
    if inverse_transform == "raw":
        data = data * libsize_raw[:, None]
    else:  # classic MAGIC behaviour
        data = data * libsize_sqrt[:, None]

    # ------------------------------------------------------------------
    #  9️⃣ Gene‑wise proportion scaling (crucial for Poisson loss)
    # ------------------------------------------------------------------
    if gene_scaling:
        if verbose:
            print("[magic_core] gene‑wise scaling (λ={:.2f})".format(gene_scal_lambda))
        data = _scale_by_gene_proportions(
            denoised=data,
            original=X_arr,
            lam=gene_scal_lambda,
            clip_min=gene_scale_clip_min,
            clip_max=gene_scale_clip_max,
        )

    # ------------------------------------------------------------------
    #  🔟 Conditional shrinkage of tiny positive values (zero‑aware)
    # ------------------------------------------------------------------
    if beta_shrink is not None and beta_shrink > 0:
        if verbose:
            print("[magic_core] zero‑aware shrinkage (β={:.3f}, thresh={:.2f})".format(
                beta_shrink, shrink_thresh))
        zero_mask = (X_arr == 0)  # original zeros
        data = _shrink_small_values_masked(
            data,
            mask_original_zero=zero_mask,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Safety – force non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0, out=data)

    return data


# --------------------------------------------------------------
#  Public API – the function required by the benchmark
# --------------------------------------------------------------

def magic_denoise(
    X,
    **kwargs,
):
    """
    Enhanced MAGIC‑style denoiser with automatic light hyper‑parameter search.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    **kwargs
        Any of the parameters accepted by the core implementation
        (knn, t, n_pca, decay, knn_max, n_hvg, svd_components,
        svd_alpha, multi_scale_weights, t_small, cumulative,
        inverse_transform, blend_alpha, beta_shrink, shrink_thresh,
        gene_scaling, gene_scal_lambda, gene_scale_clip_min,
        gene_scale_clip_max, random_state, n_jobs, verbose).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣ Convert to dense float64 and get shape
    # --------------------------------------------------------------
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣ Random state handling
    # --------------------------------------------------------------
    rnd = check_random_state(kwargs.get("random_state", None))

    # --------------------------------------------------------------
    # 2️⃣ Determine whether we have to run the internal auto‑search.
    #    The search is skipped if the user already supplied at least one
    #    of the three tunable hyper‑parameters.
    # --------------------------------------------------------------
    tunable_keys = {"t", "svd_components", "multi_scale_weights"}
    user_provided = any(k in kwargs for k in tunable_keys)

    # --------------------------------------------------------------
    # 3️⃣ If the user gave any tunable argument – just run the core routine
    #    once with the supplied (or default) parameters.
    # --------------------------------------------------------------
    if user_provided:
        return _magic_core(X_arr, kwargs, rnd)

    # --------------------------------------------------------------
    # 4️⃣ Create a masked copy of the data for cheap proxy‑MSE evaluation.
    #    5 % of the observed non‑zero entries are set to zero (minimum
    #    1 000 entries, maximum 5 000).  This mimics dropout while keeping
    #    the evaluation cheap.
    # --------------------------------------------------------------
    rows, cols = np.where(X_arr > 0)
    n_nz = rows.size
    if n_nz == 0:
        return np.zeros_like(X_arr)

    mask_n = min(5000, max(1000, n_nz // 20))          # ≈5 % (capped)
    mask_idx = rnd.choice(n_nz, size=mask_n, replace=False)
    mask_rows = rows[mask_idx]
    mask_cols = cols[mask_idx]

    X_masked = X_arr.copy()
    X_masked[mask_rows, mask_cols] = 0

    # --------------------------------------------------------------
    # 5️⃣ Candidate configurations for the search.
    #    The list is tiny (≤ 4 candidates) to stay within the time budget.
    # --------------------------------------------------------------
    candidate_params = [
        #  A) Default diffusion + HVG + moderate shrinkage
        {
            "t": 4,
            "svd_components": 80,
            "multi_scale_weights": (0.3, 0.5, 0.2),
            "n_hvg": None,                     # will trigger the 20 % default
            "beta_shrink": 0.02,
            "shrink_thresh": 0.6,
            "gene_scal_lambda": 0.5,
            "gene_scale_clip_min": 0.5,
            "gene_scale_clip_max": 2.0,
        },
        #  B) Slightly deeper diffusion, more emphasis on short‑range
        {
            "t": 5,
            "svd_components": 80,
            "multi_scale_weights": (0.2, 0.6, 0.2),
            "n_hvg": None,
            "beta_shrink": 0.025,
            "shrink_thresh": 0.5,
            "gene_scal_lambda": 0.5,
            "gene_scale_clip_min": 0.5,
            "gene_scale_clip_max": 2.0,
        },
        #  C) Fewer SVD components (often better MSE) + tighter HVG set
        {
            "t": 3,
            "svd_components": 60,
            "multi_scale_weights": (0.3, 0.5, 0.2),
            "n_hvg": int(min(2000, 0.15 * n_genes)),
            "beta_shrink": 0.02,
            "shrink_thresh": 0.6,
            "gene_scal_lambda": 0.5,
            "gene_scale_clip_min": 0.5,
            "gene_scale_clip_max": 2.0,
        },
        #  D) Aggressive low‑rank blending (small svd_alpha) + stronger gene scaling
        {
            "t": 3,
            "svd_components": 80,
            "multi_scale_weights": (0.4, 0.4, 0.2),
            "n_hvg": None,
            "beta_shrink": 0.018,
            "shrink_thresh": 0.7,
            "gene_scal_lambda": 0.3,
            "gene_scale_clip_min": 0.6,
            "gene_scale_clip_max": 1.8,
        },
    ]

    # --------------------------------------------------------------
    # 6️⃣ Reference log‑normalised matrix (used for proxy‑MSE)
    # --------------------------------------------------------------
    original_norm = _normalize_log_counts(X_arr)

    best_mse = np.inf
    best_cfg = None

    # --------------------------------------------------------------
    # 7️⃣ Iterate over candidates, evaluate proxy‑MSE on the masked entries
    # --------------------------------------------------------------
    for cfg in candidate_params:
        # Merge user‑provided (non‑tunable) kwargs with the candidate.
        params = {**kwargs, **cfg}

        denoised = _magic_core(X_masked, params, rnd)

        denoised_norm = _normalize_log_counts(denoised)

        diff = original_norm[mask_rows, mask_cols] - denoised_norm[mask_rows, mask_cols]
        mse = np.mean(diff ** 2)

        if mse < best_mse:
            best_mse = mse
            best_cfg = cfg

    # --------------------------------------------------------------
    # 8️⃣ Run the final denoising on the *full* matrix using the winning
    #    configuration.
    # --------------------------------------------------------------
    final_params = {**kwargs, **best_cfg}
    denoised_final = _magic_core(X_arr, final_params, rnd)

    return denoised_final
