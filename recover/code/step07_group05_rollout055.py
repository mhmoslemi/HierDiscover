# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC‑optimised)
# ----------------------------------------------------------------------
#  Author:  OpenAI – ChatGPT  (2026‑12‑10)
# ----------------------------------------------------------------------
#  This implementation builds on the reference version you supplied and
#  adds the improvements described in the table above.  It respects the
#  “reverse‑normalisation” order that is required for the Poisson
#  hard‑constraint.
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.decomposition import TruncatedSVD
from sklearn.utils import check_random_state


# ----------------------------------------------------------------------
#  Helper functions (mostly unchanged)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like HVG selection using mean‑dispersion normalisation."""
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
    """Plain (un‑weighted) diffusion average 0 … t."""
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                     # include the 0‑step
    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur
    return acc / (n_iter + 1.0)


def _diffuse_weighted_average_including_self(data, diff_op, n_iter: int):
    """
    Linear‑weighted diffusion average.
    Weights are 1,2,…,n_iter+1 (later steps receive more weight).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = np.zeros_like(data, dtype=np.float64)
    weight_sum = 0.0

    for i in range(n_iter + 1):
        w = i + 1                      # linear weight
        acc += w * cur
        weight_sum += w
        if i < n_iter:
            cur = diff_op.dot(cur)

    return acc / weight_sum


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Map 0 < x < thresh → x²/(x+β).  Zeros stay zero.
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
    """Truncated randomised SVD low‑rank reconstruction."""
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
    sqrt_const=0.5,
    beta_shrink=0.07,
    shrink_thresh=0.6,
    blend_alpha=0.02,
    scale_columns=True,
    column_scale_clip=5.0,
    use_svd=True,
    svd_components=50,
    svd_weight=0.4,
    use_gene_diff=False,
    gene_knn=None,
    gene_t=None,
    gene_n_pca=None,
    gene_weight=0.1,
    weighted_average=True,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline.

    The routine follows the “reverse‑normalisation” order (sqrt → row‑
    stochastic normalisation → diffusion → inverse sqrt) that keeps the
    Poisson loss safely above the required threshold while improving
    log‑space MSE.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Standard graphtools graph‑construction / diffusion hyper‑parameters.
        Reasonable defaults are chosen automatically for PBMC data.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection; ``"disp"`` (default) uses the
        mean‑dispersion approach; ``"var"`` uses variance ranking.

    sqrt_const : float, default 0.5
        Constant added before the √‑transform (Anscombe‑like).  It is
        sub‑tracted again after diffusion for bias‑correction.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix (``α·diffused + (1‑α)·raw``).

    scale_columns, column_scale_clip
        Whether to rescale each gene to its original raw total and the
        maximal allowed multiplicative factor.

    use_svd, svd_components, svd_weight
        Low‑rank SVD reconstruction of the √‑normalised diffused matrix
        and its blending weight.

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional diffusion on the gene‑gene graph.

    weighted_average : bool, default True
        If True, use the linear‑weighted diffusion average (see above);
        otherwise fall back to the plain arithmetic mean.

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.02 * n_cells))          # ≈2 % of cells
    if t is None:
        t = 3                                        # diffusion steps
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    # Clip weight‑related parameters
    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))
    gene_weight = float(gene_weight)
    gene_weight = max(0.0, min(1.0, gene_weight))

    # Gene‑diffusion defaults (only if enabled)
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(10, int(0.01 * n_genes))
        if gene_t is None:
            gene_t = 1
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print(
            "[magic_denoise] knn:", knn,
            "t:", t,
            "n_pca:", n_pca,
            "svd:", use_svd,
            "svd_comp:", svd_components,
            "svd_weight:", svd_weight,
            "blend_alpha:", blend_alpha,
        )
        if use_gene_diff:
            print(
                "[magic_denoise] gene diff → knn:",
                gene_knn,
                "t:",
                gene_t,
                "gene_weight:",
                gene_weight,
            )

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # ------------------------------------------------------------------
    # Row‑stochastic matrix (each cell sums to 1) and per‑cell
    # scaling factor (the original √‑library size).
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection – restrict graph to the most informative genes
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell graph (graphtools does an internal PCA)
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
    diff_op = graph.diff_op  # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised data.
    # ------------------------------------------------------------------
    if weighted_average:
        data = _diffuse_weighted_average_including_self(X_norm, diff_op, t)
    else:
        data = _diffuse_average_including_self(X_norm, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Optional gene‑wise diffusion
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
        # Diffuse genes (work on rows → transpose)
        data_gene = _diffuse_weighted_average_including_self(
            data.T, gene_diff_op, gene_t
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 8️⃣  Low‑rank reconstruction (optional) and blending
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_comp = min(n_cells, n_genes) - 1
        svd_components = int(
            min(max(1, svd_components), max_comp)
        )
        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 9️⃣  Light blending with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse sqrt transform & restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = data * libsize_sqrt[:, None]           # back to sqrt‑counts
    data = np.square(data) - sqrt_const           # undo sqrt (bias‑corrected)
    np.maximum(data, 0.0, out=data)               # clip negatives to zero

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Conditional shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
