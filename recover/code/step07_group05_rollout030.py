# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC‑optimised)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD


# ----------------------------------------------------------------------
#  Helper functions (same as in the reference code)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like HVG selection based on mean‑dispersion normalisation.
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
        norm_disp[mask] = (cur - cur.mean()) / (cur.std() + eps)

    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """
    Diffuse `data` with the diffusion operator `diff_op` and return the
    arithmetic mean of the states 0 … n_iter (the 0‑step is the original data).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1.0)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress values 0 < x < thresh with the mapping x → x²/(x+β).  Zeros stay zero.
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
    Rescale each gene so that its column sum matches the original raw column sum
    (clipped to avoid extreme amplification).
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


# ----------------------------------------------------------------------
#  Main denoiser
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # Graph / diffusion hyper‑parameters
    knn=None,
    t=None,
    n_pca=None,
    decay=0.5,
    knn_max=None,
    # HVG selection
    n_hvg=None,
    hvg_method="disp",
    # Low‑rank SVD
    use_svd=True,
    svd_components=None,
    svd_weight=0.15,
    # Gene‑wise diffusion (disabled by default – can be enabled by the user)
    use_gene_diff=False,
    gene_knn=None,
    gene_t=1,
    gene_n_pca=None,
    gene_weight=0.0,
    # Post‑processing
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=5.0,
    beta_shrink=0.15,
    shrink_thresh=0.7,
    # Misc
    random_state=None,
    n_jobs=2,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a MAGIC‑style diffusion pipeline
    tuned for the PBMC benchmark.

    The routine follows the *reverse‑normalisation* order (diffuse first,
    normalise later) that keeps the Poisson loss well above the required
    threshold, while a set of carefully chosen defaults improves log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg, hvg_method
        Number of highly‑variable genes and the selection method (default:
        dispersion‑based Seurat‑style).

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction with TruncatedSVD and blending weight.

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional gene‑graph diffusion (turned off by default).

    blend_alpha
        Linear blend of the diffused matrix with the raw library‑size‑normalised
        matrix (α·diffused + (1‑α)·raw).  ``0`` means no extra blending.

    scale_columns, column_scale_clip
        Whether to rescale each gene to its original total (clipped).

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small values – helps the Poisson loss.

    random_state, n_jobs, verbose
        Miscellaneous execution options.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣ Default hyper‑parameters (PBMC‑optimised)
    # ------------------------------------------------------------------
    if knn is None:
        # ≈ 3 % of cells, but at least 20 neighbours
        knn = max(20, int(0.03 * n_cells))
    if knn_max is None:
        knn_max = knn * 3
    if t is None:
        t = 2                       # shallower diffusion → lower MSE
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        # PCA on the HVG matrix; 50 components is safe for PBMCs
        n_pca = min(50, n_hvg)
    if svd_components is None:
        # Use a modest number of components (≈ 40) – enough to capture biology,
        # but not so many that we re‑introduce noise.
        svd_components = min(40, min(n_cells, n_genes) - 1)

    # Clip blending weights to [0,1]
    svd_weight = float(np.clip(svd_weight, 0.0, 1.0))
    gene_weight = float(np.clip(gene_weight, 0.0, 1.0))

    if verbose:
        print("[magic_denoise] cells:", n_cells, "genes:", n_genes)
        print("[magic_denoise] knn:", knn, "t:", t, "n_pca:", n_pca)
        print("[magic_denoise] svd:", use_svd, "components:", svd_components,
              "weight:", svd_weight)
        if use_gene_diff:
            print("[magic_denoise] gene diffusion → knn:", gene_knn,
                  "t:", gene_t, "weight:", gene_weight)

    # ------------------------------------------------------------------
    # 2️⃣ Variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣ Library‑size normalisation in sqrt‑space (each row → sum = 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣ HVG selection (optional – reduces graph size & noise)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # fallback – pure variance ranking
        var = np.var(X_norm, axis=0)
        hvgs = np.argpartition(-var, n_hvg - 1)[:n_hvg]

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣ Build the cell‑cell affinity graph (graphtools does an internal PCA)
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
    diff_op = graph.diff_op  # row‑stochastic diffusion operator

    # ------------------------------------------------------------------
    # 6️⃣ Diffuse the *full* normalised matrix.
    # ------------------------------------------------------------------
    data = _diffuse_average_including_self(X_norm, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣ Low‑rank SVD reconstruction (optional) and blending
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_comp = min(n_cells, n_genes) - 1
        n_comp = int(min(max_comp, max(1, svd_components)))
        svd_recon = _svd_reconstruct(data, n_comp, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 8️⃣ Optional gene‑wise diffusion (usually not needed for PBMC)
    # ------------------------------------------------------------------
    if use_gene_diff and gene_weight > 0.0:
        if gene_knn is None:
            gene_knn = max(10, int(0.01 * n_genes))
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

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
        # Diffuse genes (the function works on rows → transpose)
        data_gene = _diffuse_average_including_self(data.T, gene_diff_op, gene_t).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 9️⃣ Optional linear blend with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟 Clamp negatives (diffusion can introduce tiny negatives)
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → approx. counts
    data = data * libsize_sqrt[:, None]        # revert the sqrt‑library factor

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(data, beta=beta_shrink,
                                                thresh=shrink_thresh)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    return data
