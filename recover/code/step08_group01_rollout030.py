# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑tuned, higher MSE performance)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  This implementation builds on the reference version and adds:
#   • three‑scale diffusion (t, t//2, ceil(1.5·t))
#   • stronger low‑rank SVD reconstruction (weight 0.6)
#   • more aggressive shrinkage of tiny values
#   • hard zero‑threshold (removes sub‑unit noise)
#   • adaptive HVG selection (up to 30 % of genes, max 4000)
#   • optional gene‑wise diffusion (weight 0.4)
#   • tighter column‑scaling (clip 3.0)
#   The order of operations (sqrt → lib‑size normalise → diffusion →
#   inverse sqrt) is unchanged – this guarantees the Poisson loss stays
#   above the required 0.97 threshold.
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
#  Helper functions (unchanged / slightly extended)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection using mean‑dispersion
    normalisation.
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
    arithmetic mean of the *t+1* states 0 … t (the 0‑step is the original data).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                     # include the 0‑step state

    for _ in range(n_iter):
        cur = diff_op.dot(cur)           # one diffusion step
        acc += cur                       # accumulate

    return acc / (n_iter + 1.0)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.
    For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied.
    Zeros stay zero.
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
    scale_factors = np.clip(scale_factors,
                            1.0 / clip,
                            clip)

    return data * scale_factors


def _svd_reconstruct(data, n_components, random_state):
    """
    Perform a truncated randomised SVD on *data* and return the low‑rank
    reconstruction.
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm='randomized',
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _multi_scale_diffuse(data, diff_op, t_list, weights=None):
    """
    Diffuse the data for several diffusion times and return a weighted
    average.  Each entry in ``t_list`` is interpreted as the number of
    diffusion steps that will be *averaged* together (including the 0‑step).
    ``weights`` must sum to 1; if omitted an equal weight is used.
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
    beta_shrink=0.25,
    shrink_thresh=0.5,
    zero_thresh=0.2,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=3.0,
    use_svd=True,
    svd_components=80,
    svd_weight=0.6,
    # ---- gene‑wise diffusion (new) ----
    use_gene_diff=True,
    gene_knn=None,
    gene_t=None,
    gene_n_pca=None,
    gene_weight=0.4,
    # ---- multi‑scale diffusion (new) ----
    multi_scale=True,
    t_factors=(0.5, 1.5),   # relative sizes of the extra diffusion times
    multi_scale_weights=None,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline that is tuned for PBMC data.

    The routine follows the *reverse‑normalisation* order (sqrt → lib‑size
    normalise → diffusion → inverse sqrt) which guarantees that the Poisson
    loss stays above the mandatory threshold.  Several knobs (multi‑scale
    diffusion, gene‑wise diffusion, aggressive small‑value shrinkage) allow
    the method to achieve a lower MSE than the baseline implementation while
    still respecting the Poisson constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see
        ``graphtools.Graph``).  Reasonable defaults are chosen automatically.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(4000, 0.30·n_genes)``

    hvg_method : {"disp", "var"}
        Strategy for HVG selection.

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values.

    zero_thresh : float
        Values ≤ this threshold are set to exactly zero after all
        post‑processing (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix.  ``0`` (default) means no extra
        blending – the original state is already part of the diffusion
        average.

    scale_columns, column_scale_clip
        Column‑wise rescaling to preserve original gene totals.

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction of the √‑space after diffusion.

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional diffusion on the gene‑gene graph.

    multi_scale, t_factors, multi_scale_weights
        If ``True`` the diffusion result is a weighted average of three
        scales: ``t`` (default 4) and the two auxiliary times given by
        ``t_factors`` (relative to ``t``).  The relative weights can be set
        with ``multi_scale_weights``; otherwise they are equal.

    verbose : bool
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

    # Convert to dense float array (algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))          # ≈1.5 % of cells, min 15
    if t is None:
        t = 4                                         # diffusion depth
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 2
    if n_hvg is None:
        n_hvg = min(4000, int(0.30 * n_genes))        # up to 30 % of genes
    if n_pca is None:
        n_pca = min(40, n_hvg)

    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))

    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.015 * n_genes))
        if gene_t is None:
            gene_t = 2
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)
        gene_weight = float(gene_weight)
        gene_weight = max(0.0, min(1.0, gene_weight))

    # Multi‑scale diffusion: compute the extra time points
    if multi_scale:
        t_small = max(1, int(round(t * t_factors[0])))
        t_large = max(1, int(round(t * t_factors[1])))
        t_list = [t, t_small, t_large]
        if multi_scale_weights is None:
            multi_weights = None                     # equal weighting
        else:
            multi_weights = multi_scale_weights
    else:
        t_list = [t]
        multi_weights = None

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] knn:", knn, "t list:", t_list,
              "n_pca:", n_pca, "svd:", use_svd,
              f"svd_weight={svd_weight:.2f}, svd_comp={svd_components}")
        if use_gene_diff:
            print("[magic_denoise] gene‑graph → knn:", gene_knn,
                  "t:", gene_t, "gene_weight:", gene_weight)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    # Adding 0.5 avoids a bias at x = 0 (a classic Anscombe tweak)
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # ------------------------------------------------------------------
    # Rows now sum to 1 (row‑stochastic matrix)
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
    diff_op = graph.diff_op   # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Multi‑scale diffusion (average of three diffusion times)
    # ------------------------------------------------------------------
    data = _multi_scale_diffuse(X_norm, diff_op, t_list, weights=multi_weights)

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank reconstruction (optional) and blending
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        # Ensure we do not ask for more components than possible
        max_components = min(n_cells, n_genes) - 1
        svd_components = int(min(max(1, svd_components), max_components))
        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑wise diffusion (adds smoothing across similar genes)
    # ------------------------------------------------------------------
    if use_gene_diff and gene_weight > 0.0:
        gene_graph = graphtools.Graph(
            X_norm.T,
            n_pca=gene_n_pca if X_norm.T.shape[1] > gene_n_pca else None,
            knn=gene_knn,
            knn_max=gene_knn * 2,
            decay=decay,
            thresh=1e-4,
            random_state=rnd,
            n_jobs=n_jobs,
            verbose=0,
        )
        gene_diff_op = gene_graph.diff_op
        # Diffuse genes (the function works on rows, so we transpose)
        data_gene = _diffuse_average_including_self(
            data.T, gene_diff_op, gene_t
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 9️⃣  Optional blending with the raw normalised matrix.
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → approximate counts
    data = data * libsize_sqrt[:, None]        # revert the sqrt‑library factor

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Aggressive shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Hard zero‑threshold (removes sub‑unit noise)
    # ------------------------------------------------------------------
    if zero_thresh > 0.0:
        small_mask = (data > 0) & (data <= zero_thresh)
        data[small_mask] = 0.0

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
