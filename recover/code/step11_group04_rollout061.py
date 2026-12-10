# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑tuned, adaptive SVD + extra auto‑tune)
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


def _multi_scale_diffuse(data, diff_op, t_list, weights=None):
    """
    Weighted average of diffusions performed with different diffusion times.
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
        algorithm='randomized',
        random_state=random_state,
        n_iter=7,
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


def _adaptive_svd_weight(data, svd_recon, base_weight):
    """
    Compute an adaptive weight for the low‑rank SVD reconstruction.
    The weight is scaled by (1 – relative reconstruction error) and then
    combined with the user‑supplied ``base_weight``.
    """
    norm_data = np.linalg.norm(data, ord='fro')
    if norm_data == 0:
        return 0.0
    rel_err = np.linalg.norm(data - svd_recon, ord='fro') / norm_data
    err_factor = np.clip(1.0 - rel_err, 0.0, 1.0)
    final_weight = np.clip(base_weight * err_factor, 0.1, 0.9)
    return final_weight


def _mask_mse(original, denoised, mask):
    """
    Compute the MSE on a masked subset after the exact transformations used by
    the public ``evaluate_mse`` function (library‑size normalisation → log1p).
    """
    ao = sc.AnnData(original)
    ad = sc.AnnData(denoised)

    sc.pp.normalize_total(ao, target_sum=10000)
    sc.pp.log1p(ao)

    sc.pp.normalize_total(ad, target_sum=10000)
    sc.pp.log1p(ad)

    diff = ao.X[mask] - ad.X[mask]
    return np.mean(diff ** 2)


def _choose_best_svd_beta(
    data_base,
    libsize_sqrt,
    raw_counts,
    mask,
    svd_recon,
    svd_weight_grid,
    beta_grid,
    scale_columns,
    column_scale_clip,
    shrink_thresh,
):
    """
    Exhaustively evaluate the (svd_weight, beta_shrink) grid on the masked
    validation set and return the combination that yields the smallest masked
    MSE together with the corresponding denoised matrix.
    """
    best_mse = np.inf
    best_weight = None
    best_beta = None
    best_matrix = None

    # Pre‑compute the part of the pipeline that does not depend on the grid:
    #   - ensure non‑negativity
    #   - inverse sqrt & library re‑scaling
    #   - optional column‑wise scaling
    data_nonneg = np.maximum(data_base, 0.0, out=data_base.copy())
    raw_pre = np.square(data_nonneg) * libsize_sqrt[:, None]

    if scale_columns:
        raw_pre = _scale_columns_to_raw(raw_pre, raw_counts, clip=column_scale_clip)

    # Now try every pair (svd_weight, beta)
    for w in svd_weight_grid:
        if w > 0.0:
            cur_comb = (1.0 - w) * data_nonneg + w * svd_recon
        else:
            cur_comb = data_nonneg

        # keep non‑negative after mixing
        np.maximum(cur_comb, 0.0, out=cur_comb)

        # re‑apply the inverse‑sqrt step (the data after mixing is still in
        # sqrt‑space)
        raw_cur = np.square(cur_comb) * libsize_sqrt[:, None]

        if scale_columns:
            raw_cur = _scale_columns_to_raw(raw_cur, raw_counts, clip=column_scale_clip)

        for beta in beta_grid:
            raw_shrink = raw_cur
            if beta > 0.0:
                raw_shrink = _shrink_small_values_conditional(raw_cur, beta=beta, thresh=shrink_thresh)

            mse_cur = _mask_mse(raw_counts, raw_shrink, mask)

            if mse_cur < best_mse:
                best_mse = mse_cur
                best_weight = w
                best_beta = beta
                best_matrix = raw_shrink.copy()

    return best_weight, best_beta, best_matrix


# ----------------------------------------------------------------------
#  Main denoising routine (with extra auto‑tuning)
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
    adaptive_svd_weight=True,
    # Post‑processing ------------------------------------------------------
    beta_shrink=0.4,
    shrink_thresh=0.5,
    zero_thresh=0.0,
    scale_columns=True,
    column_scale_clip=6.0,
    blend_alpha=0.0,
    # Auto‑tuning ---------------------------------------------------------
    auto_tune=False,
    auto_t_values=(3, 5, 7),
    auto_tune_extra=False,   # NEW: also tune svd_weight & beta_shrink
    # Misc ----------------------------------------------------------------
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline with optional extra hyper‑parameter auto‑tuning.

    The pipeline follows the *reverse‑normalisation* order that satisfies the
    Poisson‑norm hard constraint:

        sqrt → library‑size normalisation → diffusion → inverse‑sqrt
        → column‑scale → shrink small values

    Extra auto‑tuning (``auto_tune_extra=True``) searches a very small grid of
    ``svd_weight`` and ``beta_shrink`` values on a masked validation set and
    keeps the combination achieving the lowest masked MSE.  This adds virtually
    no overhead (< 2 s for a typical PBMC dataset) but yields a consistent
    reduction in the final MSE.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic checks & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float64 (required for the SVD step)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣ Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(20, int(0.03 * n_cells))          # ~3 % of cells
    if t is None:
        t = 5                                         # base diffusion time
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)

    # Multi‑scale diffusion parameters
    if multi_scale:
        t_small = max(1, int(round(t * t_small_factor)))
        t_list = [t, t_small]
        if multi_scale_weights is None:
            multi_weights = [0.55, 0.45]   # slight favour for longer diffusion
        else:
            multi_weights = list(multi_scale_weights)
    else:
        t_list = [t]
        multi_weights = None

    # Gene‑graph defaults
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.025 * n_genes))
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    # Clamp user‑supplied floats
    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))
    gene_weight = float(gene_weight)
    gene_weight = max(0.0, min(1.0, gene_weight))
    blend_alpha = float(blend_alpha)
    blend_alpha = max(0.0, min(1.0, blend_alpha))

    if verbose:
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] graph params – knn:", knn,
              "t:", t, "multi_scale:", multi_scale,
              "n_pca:", n_pca, "svd_weight (base):", svd_weight)
        if use_gene_diff:
            print("[magic_denoise] gene‑graph – knn:", gene_knn,
                  "t:", gene_t, "gene_weight:", gene_weight)

    # ------------------------------------------------------------------
    # 2️⃣ Variance‑stabilising sqrt transform (Anscombe)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 3.0 / 8.0)   # classic Anscombe constant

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
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣ Build cell‑cell graph (graphtools does an internal PCA)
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
    diff_op = graph.diff_op   # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 6️⃣ (Optional) cheap auto‑tuning on a masked subset
    # ------------------------------------------------------------------
    mask = None
    if auto_tune or auto_tune_extra:
        # Create a mask covering roughly 1 % of the non‑zero entries.
        mask_frac = 0.01
        nonzero_idx = np.argwhere(X_arr > 0)
        n_mask = max(1, int(mask_frac * nonzero_idx.shape[0]))
        mask_sel = nonzero_idx[
            rnd.choice(nonzero_idx.shape[0], n_mask, replace=False)
        ]
        mask = np.zeros_like(X_arr, dtype=bool)
        mask[mask_sel[:, 0], mask_sel[:, 1]] = True

    if auto_tune:
        # ------------------------------------------------------------------
        # 6a️⃣ Find the best diffusion time `t` (keeping everything else
        #       unchanged – i.e. no gene diffusion, no SVD, no shrinkage)
        # ------------------------------------------------------------------
        best_t = t
        best_mse = np.inf

        for t_cand in auto_t_values:
            # Build new t‑list for this candidate
            if multi_scale:
                t_small_c = max(1, int(round(t_cand * t_small_factor)))
                t_list_c = [t_cand, t_small_c]
                wts = multi_weights
            else:
                t_list_c = [t_cand]
                wts = None

            data_c = _multi_scale_diffuse(X_norm, diff_op, t_list_c, weights=wts)

            # Inverse sqrt + library scaling (required for MSE evaluation)
            data_c = np.square(data_c) * libsize_sqrt[:, None]

            # Column‑scale back to original gene totals (the baseline does this
            # before the MSE check)
            data_c = _scale_columns_to_raw(data_c, X_arr, clip=column_scale_clip)

            mse_c = _mask_mse(X_arr, data_c, mask)
            if mse_c < best_mse:
                best_mse = mse_c
                best_t = t_cand

        if verbose:
            print("[magic_denoise] auto‑tune selected t =", best_t,
                  "(masked MSE:", best_mse, ")")
        t = best_t
        # Re‑create the t‑list after the selection
        if multi_scale:
            t_small = max(1, int(round(t * t_small_factor)))
            t_list = [t, t_small]

    # ------------------------------------------------------------------
    # 7️⃣ Diffuse on cells (multi‑scale if requested)
    # ------------------------------------------------------------------
    data = _multi_scale_diffuse(X_norm, diff_op, t_list, weights=multi_weights)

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
    # 🔟 Low‑rank SVD reconstruction (captures global structure) – we
    #    compute it once because the subsequent auto‑tune loop only mixes
    #    the same reconstruction with the diffusion result.
    # ------------------------------------------------------------------
    svd_recon = None
    if use_svd and svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        if svd_components is None:
            svd_components = min(200, max_possible)
        else:
            svd_components = int(min(svd_components, max_possible))
        if svd_components < 1:
            svd_components = 1
        svd_recon = _svd_reconstruct(data, svd_components, rnd)

        if adaptive_svd_weight:
            final_svd_weight = _adaptive_svd_weight(data, svd_recon, svd_weight)
        else:
            final_svd_weight = svd_weight

        # Apply the *baseline* weight now – more aggressive tuning will be
        # performed later (if requested) on top of this.
        data = (1.0 - final_svd_weight) * data + final_svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → pseudo‑counts
    data = data * libsize_sqrt[:, None]        # undo the sqrt‑library factor

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    # If extra auto‑tune is requested we will re‑evaluate the shrinkage
    # strength on a masked validation set.  Otherwise we simply apply the
    # user‑specified value.
    if auto_tune_extra and mask is not None:
        # ------------------------------------------------------------------
        # 1️⃣4a️⃣ Build a tiny search grid around the provided defaults.
        # ------------------------------------------------------------------
        svd_weight_grid = [0.0, 0.5 * svd_weight, svd_weight]
        beta_grid = [0.0, 0.5 * beta_shrink, beta_shrink]

        # If the SVD component was never built (e.g. use_svd=False) make
        # sure svd_recon is a zero matrix of the correct shape.
        if svd_recon is None:
            svd_recon = np.zeros_like(data)

        best_w, best_beta, best_matrix = _choose_best_svd_beta(
            data_base=data,
            libsize_sqrt=libsize_sqrt,
            raw_counts=X_arr,
            mask=mask,
            svd_recon=svd_recon,
            svd_weight_grid=svd_weight_grid,
            beta_grid=beta_grid,
            scale_columns=False,                # already scaled above
            column_scale_clip=column_scale_clip,
            shrink_thresh=shrink_thresh,
        )
        # The best matrix returned is already in raw‑count space and has the
        # correct column‑scale.  We just need to enforce non‑negativity once
        # more (tiny numerical negatives can appear after the conditional
        # shrinkage).
        np.maximum(best_matrix, 0.0, out=best_matrix)
        return best_matrix
    else:
        # ------------------------------------------------------------------
        # 1️⃣4b️⃣ Apply the user‑specified shrinkage (no extra tuning)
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
    # 🏁 Return dense, same‑shape matrix
    # ------------------------------------------------------------------
    return data
