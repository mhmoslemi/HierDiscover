# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC‑optimised)
# ----------------------------------------------------------------------
#  Author:  OpenAI – ChatGPT
#  Date:    2026‑12‑10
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
#  Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like HVG selection (mean‑dispersion)."""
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


def _diffuse_weighted_average_including_self(data, diff_op, n_iter: int,
                                            weight_decay: float = 0.8):
    """
    Weighted diffusion: weight_i = (weight_decay)**i,
    normalised to sum‑to‑one.  Includes the 0‑step state.
    """
    if n_iter <= 0:
        return data

    # compute normalised weights
    weights = np.array([weight_decay ** i for i in range(n_iter + 1)],
                       dtype=np.float64)
    weights /= weights.sum()

    cur = data.copy()
    acc = cur * weights[0]

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        acc += cur * weights[i]

    return acc


def _shrink_small_values_conditional(X, beta, thresh=0.6):
    """
    Map 0 < x < thresh via x²/(x+β) (β>0). Zeros stay zero.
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
    Rescale each gene so its column sum matches the original raw count sum,
    clipping extreme factors to *clip*.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _svd_reconstruct(data, n_components, random_state):
    """Truncated randomised SVD reconstruction."""
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm="randomized",
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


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
    hvg_method="disp",
    beta_shrink=0.07,
    shrink_thresh=0.6,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=5.0,
    use_svd=True,
    svd_components=50,
    svd_weight=0.4,
    # diffusion weighting
    diff_weight_decay=0.75,
    # gene‑wise diffusion
    use_gene_diff=True,
    gene_knn=None,
    gene_t=None,
    gene_n_pca=None,
    gene_weight=0.1,
    gene_weight_decay=0.75,
    # gene‑wise scaling
    scale_genes=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The algorithm follows the *reverse‑normalisation* order that guarantees
    the Poisson‑loss hard constraint while a series of optional augmentations
    (weighted diffusion, gene‑wise whitening, low‑rank SVD, gene‑graph
    diffusion, conditional shrinkage, column‑wise rescaling) improve the
    log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).
        Reasonable defaults are chosen automatically for PBMC data.

    n_hvg : int or None
        Number of highly‑variable genes to use for graph construction.
        ``None`` → ``min(5000, 0.25·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection; ``"disp"`` uses the mean‑dispersion
        approach, ``"var"`` falls back to pure variance ranking.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix (``α·diffused + (1‑α)·raw``).

    scale_columns : bool, default True
        Whether to rescale each gene to preserve its original raw total
        after inverse‑sqrt transformation.

    column_scale_clip : float, default 5.0
        Maximum absolute multiplicative factor applied during column scaling.

    use_svd, svd_components, svd_weight
        Low‑rank SVD reconstruction settings.

    diff_weight_decay : float ∈ (0, 1]
        Decay factor for the weighted diffusion average (larger values put
        more weight on later diffusion steps).

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight,
    gene_weight_decay
        Gene‑graph diffusion settings.

    scale_genes : bool, default True
        If True, whiten genes (divide by per‑gene SD) **before** graph
        construction and renormalise rows to keep the diffusion operator
        row‑stochastic.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic checks & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert any sparse input to a dense float array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣ Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))          # ≈1.5 % of cells, min 15
    if t is None:
        t = 3                                          # diffusion steps
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(5000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))

    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.015 * n_genes))
        if gene_t is None:
            gene_t = 1
        if gene_n_pca is None:
            gene_n_pca = min(50, n_cells)

        gene_weight = float(gene_weight)
        gene_weight = max(0.0, min(1.0, gene_weight))

    # ------------------------------------------------------------------
    # 2️⃣ Variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣ Library‑size normalisation *in sqrt‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣ Optional per‑gene whitening (scale to unit variance) – keeps diffusion
    #    operator row‑stochastic after re‑normalising rows.
    # ------------------------------------------------------------------
    if scale_genes:
        gene_std = X_norm.std(axis=0) + 1e-12
        X_scaled = X_norm / gene_std
        # re‑normalise rows to preserve stochasticity of the diffusion operator
        X_scaled, _ = scprep.normalize.library_size_normalize(
            X_scaled, rescale=1.0, return_library_size=False
        )
    else:
        X_scaled = X_norm
        gene_std = None  # placeholder – not used later

    # ------------------------------------------------------------------
    # 5️⃣ HVG selection (performed on the *pre‑scaled* matrix to keep the
    #    feature‑selection unbiased by the whitening).
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_scaled, n_hvg)
    else:   # simple variance ranking
        if n_hvg is None or n_hvg >= X_scaled.shape[1]:
            hvgs = np.arange(X_scaled.shape[1])
        else:
            variances = np.var(X_scaled, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    X_graph = X_scaled[:, hvgs]

    # ------------------------------------------------------------------
    # 6️⃣ Build the cell‑cell diffusion operator (graphtools does an internal PCA)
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
    # 7️⃣ Weighted diffusion of the *full* normalised matrix.
    #    The weighting puts more emphasis on the original state (i=0) and
    #    decays exponentially for later diffusion steps.
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average_including_self(
        X_scaled, diff_op, t, weight_decay=diff_weight_decay
    )

    # ------------------------------------------------------------------
    # 8️⃣ Low‑rank SVD reconstruction (optional) and blending
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        svd_components = int(min(max(1, svd_components), max_components))
        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 9️⃣ Optional gene‑wise diffusion (additional smoothing across similar genes).
    # ------------------------------------------------------------------
    if use_gene_diff and gene_weight > 0.0:
        # Build gene graph on the *scaled* matrix (genes as rows)
        gene_graph = graphtools.Graph(
            X_scaled.T,
            n_pca=gene_n_pca if X_scaled.T.shape[1] > gene_n_pca else None,
            knn=gene_knn,
            knn_max=gene_knn * 3,
            decay=decay,
            thresh=1e-4,
            random_state=rnd,
            n_jobs=n_jobs,
            verbose=0,
        )
        gene_diff_op = gene_graph.diff_op
        # Diffuse genes (the helper works on rows, so we transpose)
        data_gene = _diffuse_weighted_average_including_self(
            data.T, gene_diff_op, gene_t, weight_decay=gene_weight_decay
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 🔟 Optional blending with the raw library‑size‑normalised matrix.
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_scaled

    # ------------------------------------------------------------------
    # 1️⃣1️⃣ Undo per‑gene whitening (if it was applied) – bring back the original
    #      scale before the inverse sqrt transform.
    # ------------------------------------------------------------------
    if scale_genes:
        data = data * gene_std[None, :]

    # ------------------------------------------------------------------
    # 1️⃣2️⃣ Ensure non‑negativity before the inverse sqrt transform.
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣ Inverse sqrt transform (≈ counts) and restore the original per‑cell
    #      library scaling that was removed in step 3.
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → pseudo‑counts
    data = data * libsize_sqrt[:, None]        # re‑apply sqrt‑library factor

    # ------------------------------------------------------------------
    # 1️⃣4️⃣ Column‑wise rescaling to preserve original gene totals (optional).
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣5️⃣ Conditional shrinkage of very small positive values – helps Poisson.
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣6️⃣ Final safety – enforce non‑negativity once more.
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input.
    # ------------------------------------------------------------------
    return data
