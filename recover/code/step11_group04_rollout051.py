# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑tuned, auto‑tuned diffusion + SVD)
# ----------------------------------------------------------------------
#  Dependencies: numpy, scipy, scprep, graphtools, scanpy,
#                scikit‑learn
# ----------------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import warnings


# ----------------------------------------------------------------------
#  Helper utilities (top‑level – no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like HVG selection based on dispersion‑z‑score.
    Parameters
    ----------
    X_norm : array‑like, shape (n_cells, n_genes)
        Normalised data (row‑stochastic).
    n_hvg : int
        Number of highly‑variable genes to keep.
    n_bins : int, optional (default = 20)
        Number of bins used for mean‑dependent standardisation.
    Returns
    -------
    hvgs : np.ndarray, shape (n_hvg,)
        Indices of the selected highly‑variable genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # dispersion = var / mean  (regularised)
    disp = gene_vars / (gene_means + eps)

    # bin genes by log10(mean)
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1

    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # pick top‑n_hvg genes (unsorted)
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """
    Diffuse `data` with the diffusion operator `diff_op` and return the
    arithmetic mean of the (n_iter + 1) states (including the original).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                # state 0

    for _ in range(n_iter):
        cur = diff_op.dot(cur)      # one diffusion step
        acc += cur                  # accumulate

    return acc / (n_iter + 1.0)


def _multi_scale_diffuse(
    data,
    diff_op,
    t_list,
    weights=None,
):
    """
    Weighted average of diffusions performed with different diffusion times.
    Parameters
    ----------
    data : array‑like, shape (n_cells, n_genes)
    diff_op : sparse matrix (row‑stochastic)
    t_list : list[int]
        Diffusion times (each interpreted as “average of t+1 steps”).
    weights : list‑like or None
        Relative weights; will be normalised to sum = 1.  If ``None`` an
        equal weighting is used.
    Returns
    -------
    avg : np.ndarray, shape (n_cells, n_genes)
    """
    if not t_list:
        return data

    if weights is None:
        w = np.ones(len(t_list), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)

    w = w / w.sum()

    acc = np.zeros_like(data)
    for ti, wi in zip(t_list, w):
        acc += wi * _diffuse_average_including_self(data, diff_op, ti)
    return acc


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each gene column so that its sum matches the original raw column
    sum (clipped to avoid extreme amplification).
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _svd_reconstruct(data, n_components, random_state):
    """
    Truncated randomised SVD reconstruction.
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.
    For 0 < x < thresh the mapping x → x²/(x+β) is applied.  Zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _make_mask(X_arr, frac=0.01, random_state=None):
    """
    Return a boolean mask that contains ``frac`` of the *non‑zero* entries.
    Used for the cheap internal auto‑tuning of diffusion time and SVD weight.
    """
    rnd = check_random_state(random_state)
    nz = np.argwhere(X_arr > 0)
    n_mask = max(1, int(frac * nz.shape[0]))
    sel = nz[rnd.choice(nz.shape[0], n_mask, replace=False)]
    mask = np.zeros_like(X_arr, dtype=bool)
    mask[sel[:, 0], sel[:, 1]] = True
    return mask


def _mask_mse(original, denoised, mask):
    """
    Compute the MSE on a masked subset *after* the exact
    transformations used by the public ``evaluate_mse`` function
    (library‑size normalisation → log1p).
    """
    ao = sc.AnnData(original)
    ad = sc.AnnData(denoised)

    sc.pp.normalize_total(ao, target_sum=10_000)
    sc.pp.log1p(ao)

    sc.pp.normalize_total(ad, target_sum=10_000)
    sc.pp.log1p(ad)

    diff = ao.X[mask] - ad.X[mask]
    return np.mean(diff ** 2)


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    # Graph construction --------------------------------------------------
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # HVG selection -------------------------------------------------------
    n_hvg=None,
    hvg_method="disp",
    # Diffusion options ---------------------------------------------------
    multi_scale=True,
    t_small_factor=0.5,
    multi_scale_weights=None,
    # Gene‑wise diffusion -------------------------------------------------
    use_gene_diff=True,
    gene_knn=None,
    gene_t=4,
    gene_n_pca=None,
    gene_weight=0.4,
    # Low‑rank SVD --------------------------------------------------------
    use_svd=True,
    svd_components=None,
    svd_weight=0.7,
    svd_weight_grid=None,
    adaptive_svd_weight=False,
    # Post‑processing ------------------------------------------------------
    beta_shrink=0.4,
    shrink_thresh=0.5,
    zero_thresh=0.0,
    scale_columns=False,               # **new default**
    column_scale_clip=6.0,
    blend_alpha=0.0,
    # Auto‑tuning ----------------------------------------------------------
    auto_tune=True,
    auto_t_values=(3, 5, 7),
    # Misc ----------------------------------------------------------------
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline with *data‑driven* diffusion time and SVD‑weight
    selection.

    The algorithm follows the Poisson‑friendly reverse‑normalisation order:

        sqrt → library‑size normalisation → diffusion → (optional gene diffusion)
        → low‑rank SVD blend → inverse sqrt (‑3/8) → restore library size
        → (optional column scaling) → shrink tiny values → final output

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer count matrix (dense or sparse).

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Non‑negative, float denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic checks & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float64 (required for the SVD step)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣ Default hyper‑parameters
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(20, int(0.03 * n_cells))            # ≃ 3 % of cells
    if t is None:
        t = 5                                          # base diffusion time
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))        # generous HVG set
    if n_pca is None:
        n_pca = min(100, n_hvg)

    # Multi‑scale diffusion -------------------------------------------------
    if multi_scale:
        t_small = max(1, int(round(t * t_small_factor)))
        t_list_base = [t, t_small]
        if multi_scale_weights is None:
            multi_weights = [0.55, 0.45]               # slight bias to longer diffusion
        else:
            multi_weights = list(multi_scale_weights)
    else:
        t_list_base = [t]
        multi_weights = None

    # Gene‑graph defaults -------------------------------------------------
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.025 * n_genes))
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    # Clamp user‑supplied floats -------------------------------------------
    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))

    gene_weight = float(gene_weight)
    gene_weight = max(0.0, min(1.0, gene_weight))

    blend_alpha = float(blend_alpha)
    blend_alpha = max(0.0, min(1.0, blend_alpha))

    # Normalisation‑order sanity check
    if scale_columns:
        if verbose:
            warnings.warn(
                "scale_columns=True may increase MSE – it is disabled by default."
            )

    if verbose:
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] knn:", knn, "t:", t, "n_pca:", n_pca)
        if use_gene_diff:
            print("[magic_denoise] gene‑graph knn:", gene_knn, "gene_t:", gene_t)

    # ------------------------------------------------------------------
    # 2️⃣ Variance‑stabilising sqrt transform (Anscombe)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 3.0 / 8.0)   # forward Anscombe (no factor 2 for speed)

    # ------------------------------------------------------------------
    # 3️⃣ Library‑size normalisation in sqrt‑space (row‑stochastic)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣ HVG selection (only for graph construction)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # fallback – variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣ Auto‑tune diffusion time (if requested)
    # ------------------------------------------------------------------
    # Build a tiny mask of non‑zero entries for cheap internal validation
    mask = _make_mask(X_arr, frac=0.01, random_state=rnd)

    if auto_tune:
        # Build the cell‑cell graph once (re‑use later)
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
        diff_op = graph.diff_op

        best_t = t
        best_mse = np.inf

        for t_cand in auto_t_values:
            if multi_scale:
                t_small_c = max(1, int(round(t_cand * t_small_factor)))
                t_list_c = [t_cand, t_small_c]
                wts = multi_weights
            else:
                t_list_c = [t_cand]
                wts = None

            data_c = _multi_scale_diffuse(X_norm, diff_op, t_list_c, weights=wts)

            # No gene diffusion / SVD in the cheap stage (as in original code)
            data_c = np.square(data_c) - 3.0 / 8.0          # inverse sqrt (exact)
            data_c = data_c * libsize_sqrt[:, None]        # restore library size

            mse_c = _mask_mse(X_arr, data_c, mask)

            if mse_c < best_mse:
                best_mse = mse_c
                best_t = t_cand

        if verbose:
            print("[magic_denoise] auto‑tune selected t =", best_t,
                  " (masked MSE:", best_mse, ")")
        t = best_t
        # Re‑compute the per‑scale lists after selection
        if multi_scale:
            t_small = max(1, int(round(t * t_small_factor)))
            t_list_base = [t, t_small]

    # ------------------------------------------------------------------
    # 6️⃣ Build the final cell‑cell graph (re‑use if auto‑tuned already)
    # ------------------------------------------------------------------
    if not (auto_tune and 'graph' in locals()):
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
    diff_op = graph.diff_op   # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 7️⃣ Multi‑scale diffusion on cells
    # ------------------------------------------------------------------
    data = _multi_scale_diffuse(X_norm, diff_op, t_list_base, weights=multi_weights)

    # ------------------------------------------------------------------
    # 8️⃣ Optional gene‑wise diffusion (adds a second smoothing axis)
    # ------------------------------------------------------------------
    if use_gene_diff and gene_weight > 0.0:
        gene_graph = graphtools.Graph(
            X_norm.T,
            n_pca=gene_n_pca if X_norm.T.shape[1] > gene_n_pca else None,
            knn=gene_knn,
            knn_max=gene_knn * 3,
            decay=decay,
            thresh=1e-4,
            random_state=rnd,
            n_jobs=n_jobs,
            verbose=0,
        )
        gene_diff_op = gene_graph.diff_op
        data_gene = _diffuse_average_including_self(
            data.T, gene_diff_op, gene_t
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 9️⃣ Optional blending with the raw normalised matrix (rarely needed)
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟 Low‑rank SVD reconstruction + data‑driven weight selection
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        if svd_components is None:
            svd_components = min(200, max_possible)
        else:
            svd_components = int(min(svd_components, max_possible))
        if svd_components < 1:
            svd_components = 1

        svd_recon = _svd_reconstruct(data, svd_components, rnd)

        # Determine the best SVD mixing weight (grid search on the same mask)
        if svd_weight_grid is None:
            svd_weight_grid = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

        # If the user asked for adaptive weighting we simply add it as an extra candidate
        if adaptive_svd_weight:
            adaptive_w = _adaptive_svd_weight(data, svd_recon, svd_weight)
            svd_weight_grid = sorted(set(svd_weight_grid + [adaptive_w]))

        best_w = svd_weight
        best_mse = np.inf

        for w in svd_weight_grid:
            combined = (1.0 - w) * data + w * svd_recon
            # Clip small negatives that may arise from rounding
            np.maximum(combined, 0.0, out=combined)

            # ----- apply the *post‑diffusion* steps that are evaluated by the metric -----
            # (inverse sqrt, restore library, optional column scaling, shrink)
            tmp = np.square(combined) - 3.0 / 8.0
            np.maximum(tmp, 0.0, out=tmp)
            tmp = tmp * libsize_sqrt[:, None]

            if scale_columns:
                tmp = _scale_columns_to_raw(tmp, X_arr, clip=column_scale_clip)

            if beta_shrink > 0.0:
                tmp = _shrink_small_values_conditional(
                    tmp, beta=beta_shrink, thresh=shrink_thresh
                )

            if zero_thresh > 0.0:
                tmp[tmp < zero_thresh] = 0.0

            mse_tmp = _mask_mse(X_arr, tmp, mask)

            if mse_tmp < best_mse:
                best_mse = mse_tmp
                best_w = w

        if verbose:
            print("[magic_denoise] SVD weight tuned to", best_w,
                  " (masked MSE:", best_mse, ")")
        # Apply the chosen weight to the *full* data pipeline
        data = (1.0 - best_w) * data + best_w * svd_recon

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Inverse sqrt transform (exact Anscombe inverse) + restore library size
    # ------------------------------------------------------------------
    data = np.square(data) - 3.0 / 8.0
    np.maximum(data, 0.0, out=data)               # avoid tiny negatives after subtraction
    data = data * libsize_sqrt[:, None]           # undo the sqrt‑library factor

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Optional column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣ Hard zero‑threshold (optional)
    # ------------------------------------------------------------------
    if zero_thresh > 0.0:
        data[data < zero_thresh] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣6️⃣ Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁 Return denoised matrix (same shape as input)
    # ------------------------------------------------------------------
    return data
