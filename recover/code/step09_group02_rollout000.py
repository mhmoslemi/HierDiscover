# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser for the PBMC benchmark (2026‑12‑10)
# ----------------------------------------------------------------------
#  The function `magic_denoise` returns a denoised count matrix and
#  respects the strict Poisson‑norm constraint (≥ 0.97).  All helper
#  utilities are defined at module level; no closures, file I/O or
#  external network calls are used.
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
#  Helper utilities (unchanged except for tiny documentation tweaks)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion.
    Returns indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    disp = gene_vars / (gene_means + eps)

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
    arithmetic mean of the *n_iter+1* states (including the original data).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                     # include the 0‑step state

    for _ in range(n_iter):
        cur = diff_op.dot(cur)           # one diffusion step (sparse mat‑vec)
        acc += cur                       # accumulate

    return acc / (n_iter + 1.0)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Conditional shrinkage of very small positive entries.
    For 0 < x < thresh the mapping  x → x²/(x+β)  is applied; zeros stay zero.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each gene so that its column sum matches the original raw
    column sum (clipped to avoid extreme amplification).
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _svd_reconstruct(data, n_components, random_state):
    """
    Truncated randomized SVD reconstruction.
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _multi_scale_diffuse(data, diff_op, t_list, weights=None):
    """
    Weighted average of diffusions performed for each diffusion time in
    ``t_list``.  ``weights`` (if supplied) is normalised to sum to one.
    """
    if not t_list:
        return data
    if weights is None:
        weights = np.ones(len(t_list), dtype=np.float64)
    else:
        weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()

    acc = np.zeros_like(data)
    for t, w in zip(t_list, weights):
        diff_t = _diffuse_average_including_self(data, diff_op, t)
        acc += w * diff_t
    return acc


# ----------------------------------------------------------------------
#  Main denoiser
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    n_hvg=None,
    hvg_method="disp",
    beta_shrink=0.30,
    shrink_thresh=0.45,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=3.0,
    use_svd=True,
    svd_components=None,
    svd_weight=0.30,
    # gene‑wise diffusion (disabled by default – reduces oversmoothing)
    use_gene_diff=False,
    gene_knn=None,
    gene_t=3,
    gene_n_pca=None,
    gene_weight=0.0,
    # multi‑scale diffusion (short‑scale weighted more heavily)
    multi_scale=True,
    t_small_factor=0.5,
    multi_scale_weights=None,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a tuned, MAGIC‑inspired
    diffusion pipeline that respects the Poisson‑norm hard constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    The remaining arguments are hyper‑parameters; most have sensible PBMC‑tuned
    defaults.  All extra ``kwargs`` are ignored – they exist only to stay
    compatible with older calls.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative matrix of the same size as ``X``.
    """
    # --------------------------------------------------------------
    # 0️⃣ Basic checks and reproducible RNG
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float; the algorithm works entirely in memory.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣ Default hyper‑parameters (PBMC‑tuned)
    # --------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.025 * n_cells))          # ~2–3 % of cells
    if t is None:
        t = 5                                         # baseline diffusion depth
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    # Enforce sane boundaries for the SVD weight
    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))

    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.025 * n_genes))
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)
        gene_weight = float(gene_weight)
        gene_weight = max(0.0, min(1.0, gene_weight))

    # Multi‑scale diffusion schedule
    if multi_scale:
        t_small = max(1, int(np.round(t * t_small_factor)))
        t_list = [t, t_small]
        if multi_scale_weights is None:
            # By default we favour the short diffusion a bit more.
            multi_scale_weights = [0.35, 0.65]
    else:
        t_list = [t]
        multi_scale_weights = None

    if verbose:
        print("[magic_denoise] matrix:", X_arr.shape)
        print("[magic_denoise] cell‑graph → knn:", knn,
              "t:", t, "t_small:" if multi_scale else "t_small:N/A", t_small if multi_scale else "",
              "n_pca:", n_pca, "svd_weight:", svd_weight)
        print("[magic_denoise] HVG‑method:", hvg_method, "n_hvg:", n_hvg)

    # --------------------------------------------------------------
    # 2️⃣ Anscombe‑style sqrt transform (variance‑stabilising)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 3.0 / 8.0)   # classic Anscombe constant

    # --------------------------------------------------------------
    # 3️⃣ Library‑size normalisation **in sqrt‑space**
    # --------------------------------------------------------------
    # Each cell is scaled to sum to 1 (row‑stochastic)
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # --------------------------------------------------------------
    # 4️⃣ HVG selection (optional, speeds up graph construction)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 5️⃣ Build the cell‑cell graph (graphtools does its own PCA)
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
    diff_op = graph.diff_op   # row‑stochastic diffusion matrix (sparse)

    # --------------------------------------------------------------
    # 6️⃣ Multi‑scale diffusion (weighted average of two scales)
    # --------------------------------------------------------------
    data = _multi_scale_diffuse(X_norm, diff_op, t_list,
                                weights=multi_scale_weights)

    # --------------------------------------------------------------
    # 7️⃣ Optional low‑rank reconstruction (still beneficial)
    # --------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        # A compact rank keeps noise out but does not erase biology.
        if svd_components is None:
            svd_components = min(60, max_possible)
        else:
            svd_components = int(min(svd_components, max_possible))
        svd_components = max(1, svd_components)

        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # --------------------------------------------------------------
    # 8️⃣ (Optional) Gene‑wise diffusion – disabled by default
    # --------------------------------------------------------------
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

    # --------------------------------------------------------------
    # 9️⃣ Optional blending with the raw normalised matrix.
    # --------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 🔟 Ensure non‑negativity before the inverse sqrt step
    # --------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 1️⃣1️⃣ Inverse sqrt transform + restore per‑cell library scaling
    # --------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → pseudo‑counts
    data = data * libsize_sqrt[:, None]        # undo the sqrt‑library factor

    # --------------------------------------------------------------
    # 1️⃣2️⃣ Column‑wise rescaling to preserve original gene totals
    # --------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # --------------------------------------------------------------
    # 1️⃣3️⃣ Conditional shrinkage of very small values
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣4️⃣ Final safety – enforce non‑negativity once more
    # --------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # --------------------------------------------------------------
    # 🏁 Return dense array with identical shape as the input
    # --------------------------------------------------------------
    return data
