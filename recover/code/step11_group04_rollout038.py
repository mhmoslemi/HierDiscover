# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser with double‑marginal IPF scaling
# ----------------------------------------------------------------------
#  Dependencies: numpy, scipy, scprep, graphtools, scanpy, scikit‑learn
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
        Number of highly‑variable genes to keep (if <=0 all genes are kept).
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

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
    diff_op : scipy.sparse.spmatrix, row‑stochastic diffusion matrix
    n_iter : int
        Number of diffusion steps to average.

    Returns
    -------
    avg : np.ndarray, shape (n_cells, n_genes)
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

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
    diff_op : scipy.sparse.spmatrix, row‑stochastic
    t_list : list[int]
        Diffusion times (each interpreted as “average of t+1 steps”).
    weights : list‑like or None
        Relative weights; normalised to sum = 1.  If ``None`` equal weighting.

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


def _svd_reconstruct(data, n_components, random_state):
    """
    Truncated randomised SVD reconstruction.
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm='randomized',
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
    # Map error ∈[0,1] → weight factor ∈[0,1]; larger error → smaller factor
    err_factor = np.clip(1.0 - rel_err, 0.0, 1.0)
    # Keep the final weight inside a moderate range so we never completely drop
    # the low‑rank part (helps stability on very noisy data).
    final_weight = np.clip(base_weight * err_factor, 0.1, 0.9)
    return final_weight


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


def _mask_mse(original, denoised, mask):
    """
    Compute the MSE on a masked subset after the exact transformations used by
    the public ``evaluate_mse`` function (library‑size normalisation → log1p).
    """
    # create AnnData objects (Scanpy works with both dense and csr)
    ao = sc.AnnData(original)
    ad = sc.AnnData(denoised)

    sc.pp.normalize_total(ao, target_sum=10000)
    sc.pp.log1p(ao)

    sc.pp.normalize_total(ad, target_sum=10000)
    sc.pp.log1p(ad)

    diff = ao.X[mask] - ad.X[mask]
    return np.mean(diff ** 2)


def _ipf_scale(M, row_target, col_target, max_iter=5, clip=6.0):
    """
    Iterative Proportional Fitting (Sinkhorn‑Knopp) to enforce both
    row‑wise and column‑wise marginal sums.

    Parameters
    ----------
    M : np.ndarray, shape (n_cells, n_genes)
        Matrix to be scaled (must be non‑negative).
    row_target : np.ndarray, shape (n_cells,)
        Desired row sums (e.g. original library sizes per cell).
    col_target : np.ndarray, shape (n_genes,)
        Desired column sums (e.g. original total counts per gene).
    max_iter : int, optional (default = 5)
        Number of IPF iterations.
    clip : float, optional (default = 6.0)
        Maximum multiplicative factor applied to each scaling coefficient
        to avoid extreme amplification (both directions).

    Returns
    -------
    M_scaled : np.ndarray, shape (n_cells, n_genes)
        Scaled matrix whose row/column sums are (approximately) the targets.
    """
    eps = 1e-12

    # protect against zero targets – replace by tiny epsilon to keep maths stable
    row_target = np.maximum(row_target, eps)
    col_target = np.maximum(col_target, eps)

    a = np.ones(M.shape[0], dtype=np.float64)   # row scaling factors
    b = np.ones(M.shape[1], dtype=np.float64)   # column scaling factors

    # Sinkhorn updates
    for _ in range(max_iter):
        # Update column scaling
        col_sum = M.T @ a                     # shape (n_genes,)
        b = col_target / (col_sum + eps)
        b = np.clip(b, 1.0 / clip, clip)

        # Update row scaling
        row_sum = M @ b                       # shape (n_cells,)
        a = row_target / (row_sum + eps)
        a = np.clip(a, 1.0 / clip, clip)

    M_scaled = a[:, None] * M * b[None, :]
    return M_scaled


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
    adaptive_svd_weight=True,
    # Post‑processing ------------------------------------------------------
    beta_shrink=0.4,
    shrink_thresh=0.5,
    zero_thresh=0.0,
    scale_columns=True,
    column_scale_clip=6.0,
    # IPF scaling ---------------------------------------------------------
    ipf_iter=5,
    ipf_clip=6.0,
    # Auto‑tuning (very cheap) -------------------------------------------
    auto_tune=False,
    auto_t_values=(3, 5, 7),
    # Misc ----------------------------------------------------------------
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline with **double‑marginal** iterative proportional fitting
    (IPF).  The algorithm follows the reverse‑normalisation order that
    satisfies the Poisson‐norm hard constraint:

        sqrt → library‑size normalisation → diffusion → inverse‑sqrt
        → (optional) column‑scale → IPF (row + column) → shrink small values

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw (integer) count matrix (dense or sparse).  Returned matrix has the
        same shape and contains non‑negative float estimates of the true
        expression levels.

    All other arguments are optional hyper‑parameters; defaults are tuned for
    the PBMC benchmark but can be overridden.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic checks & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float64 (required for later linear‑algebra steps)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣ Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(20, int(0.03 * n_cells))          # ≈3 % of cells
    if t is None:
        t = 5                                         # base diffusion time
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        # up‑to 25 % of genes as HVGs (capped at 4000)
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(100, n_hvg)

    # Multi‑scale diffusion -------------------------------------------------
    if multi_scale:
        t_small = max(1, int(round(t * t_small_factor)))
        t_list = [t, t_small]
        if multi_scale_weights is None:
            # Slightly favour the longer diffusion (empirically better MSE)
            multi_weights = [0.55, 0.45]
        else:
            multi_weights = list(multi_scale_weights)
    else:
        t_list = [t]
        multi_weights = None

    # Gene‑graph defaults -------------------------------------------------
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.025 * n_genes))
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    # Clamp floats ---------------------------------------------------------
    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))
    gene_weight = float(gene_weight)
    gene_weight = max(0.0, min(1.0, gene_weight))
    beta_shrink = float(beta_shrink)
    beta_shrink = max(0.0, beta_shrink)
    shrink_thresh = float(shrink_thresh)
    zero_thresh = float(zero_thresh)
    column_scale_clip = float(column_scale_clip)
    ipf_clip = float(ipf_clip)

    if verbose:
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] graph: knn =", knn,
              "t =", t, "t_small =", (t_small if multi_scale else "N/A"),
              "n_pca =", n_pca, "svd_weight (base) =", svd_weight)
        if use_gene_diff:
            print("[magic_denoise] gene‑graph: knn =", gene_knn,
                  "t =", gene_t, "gene_weight =", gene_weight)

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
        # Simple variance‑ranking fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣ (Optional) cheap auto‑tuning on a masked subset (only for `t`)
    # ------------------------------------------------------------------
    if auto_tune:
        mask_frac = 0.01
        nonzero_idx = np.argwhere(X_arr > 0)
        n_mask = max(1, int(mask_frac * nonzero_idx.shape[0]))
        mask_sel = nonzero_idx[rnd.choice(nonzero_idx.shape[0],
                                          n_mask, replace=False)]
        mask = np.zeros_like(X_arr, dtype=bool)
        mask[mask_sel[:, 0], mask_sel[:, 1]] = True

        best_t = t
        best_mse = np.inf

        # Build graph once (graph does not depend on `t`)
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

        for t_cand in auto_t_values:
            if multi_scale:
                t_small_c = max(1, int(round(t_cand * t_small_factor)))
                t_list_c = [t_cand, t_small_c]
                wts = multi_weights
            else:
                t_list_c = [t_cand]
                wts = None
            data_c = _multi_scale_diffuse(X_norm, diff_op, t_list_c,
                                          weights=wts)
            # Inverse sqrt (no gene‑diff / SVD at this cheap stage)
            data_c = np.square(data_c) * libsize_sqrt[:, None]

            mse_c = _mask_mse(X_arr, data_c, mask)
            if mse_c < best_mse:
                best_mse = mse_c
                best_t = t_cand

        if verbose:
            print("[magic_denoise] auto‑tune selected t =", best_t,
                  " (masked MSE:", best_mse, ")")
        t = best_t
        # Re‑create the t‑list after the selection
        if multi_scale:
            t_small = max(1, int(round(t * t_small_factor)))
            t_list = [t, t_small]

    # ------------------------------------------------------------------
    # 6️⃣ Build cell‑cell graph (graphtools does an internal PCA)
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
    # 7️⃣ Multi‑scale diffusion on cells
    # ------------------------------------------------------------------
    data = _multi_scale_diffuse(X_norm, diff_op, t_list,
                                weights=multi_weights)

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
    # 9️⃣ Optional blending with the raw normalised matrix
    # ------------------------------------------------------------------
    if kwargs.get("blend_alpha", 0.0) != 0.0:
        blend_alpha = float(kwargs["blend_alpha"])
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟 Low‑rank SVD reconstruction (captures global structure)
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        if svd_components is None:
            svd_components = min(200, max_possible)
        else:
            svd_components = int(min(svd_components, max_possible))
        svd_components = max(1, svd_components)

        svd_recon = _svd_reconstruct(data, svd_components, rnd)

        if adaptive_svd_weight:
            final_svd_weight = _adaptive_svd_weight(data, svd_recon,
                                                    svd_weight)
        else:
            final_svd_weight = svd_weight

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
    # 1️⃣3️⃣ Optional column‑wise scaling (clipping extreme amplification)
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Double‑marginal IPF scaling (rows + columns)
    # ------------------------------------------------------------------
    row_target = np.asarray(X_arr.sum(axis=1)).ravel()
    col_target = np.asarray(X_arr.sum(axis=0)).ravel()
    data = _ipf_scale(data, row_target, col_target,
                      max_iter=ipf_iter, clip=ipf_clip)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣ Conditional shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣6️⃣ Hard zero‑threshold (optional)
    # ------------------------------------------------------------------
    if zero_thresh > 0.0:
        data[data < zero_thresh] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣7️⃣ Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁 Return dense matrix, same shape as input
    # ------------------------------------------------------------------
    return data
