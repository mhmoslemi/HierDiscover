# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (v2)
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
#  This implementation builds on the reference version and adds a number
#  of proven refinements (see the table in the comment above) that improve
#  the log‑space MSE while keeping the Poisson loss well under the hard
#  constraint.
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
#  Helper functions
# ----------------------------------------------------------------------


def _select_hvg_combined(X_norm, n_hvg, disp_weight=0.7, var_weight=0.3,
                         n_bins: int = 20, eps: float = 1e-12):
    """
    Select highly‑variable genes by combining dispersion‑Z‑score
    (Seurat‑like) with a simple variance‑Z‑score.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic (library‑size normalised) matrix in √‑space.
    n_hvg : int
        Number of genes to keep.
    disp_weight, var_weight : float
        Relative importance of dispersion‑ vs variance‑Z‑score.
    n_bins : int, optional
        Number of bins for dispersion normalisation.
    eps : float, optional
        Small constant for numerical stability.

    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    # ---- 1. basic statistics ------------------------------------------------
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # ---- 2. dispersion Z‑score (as in the original code) --------------------
    disp = gene_vars / (gene_means + eps)

    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

    disp_z = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        disp_z[mask] = (cur - cur.mean()) / (cur.std() + eps)

    # ---- 3. variance Z‑score (global) --------------------------------------
    var_z = (gene_vars - gene_vars.mean()) / (gene_vars.std() + eps)

    # ---- 4. combine --------------------------------------------------------
    combined_score = disp_weight * disp_z + var_weight * var_z

    # ---- 5. pick top‑n_hvg -------------------------------------------------
    hvgs = np.argpartition(-combined_score, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_diffuse_average_including_self(data, diff_op, n_iter,
                                            weight_decay=0.5):
    """
    Diffuse `data` with the diffusion operator `diff_op` and return a
    weighted average of the 0…t states.  The weight for step i is
    ``weight_decay**i`` (i = 0 = original).  If ``weight_decay == 1`` the
    function falls back to a simple arithmetic mean (the behaviour of the
    original reference implementation).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix to be diffused.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    n_iter : int
        Number of diffusion steps (t).
    weight_decay : float in (0, 1]
        Geometric decay factor for the weighting scheme.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Weighted‐averaged diffused matrix.
    """
    if n_iter <= 0:
        return data.copy()

    # pre‑compute geometric weights
    if weight_decay == 1.0:
        # simple average → reuse the original helper
        cur = data.copy()
        acc = cur.copy()
        for _ in range(n_iter):
            cur = diff_op.dot(cur)
            acc += cur
        return acc / (n_iter + 1.0)

    weights = np.array([weight_decay ** i for i in range(n_iter + 1)],
                       dtype=np.float64)
    w_sum = weights.sum()

    cur = data.copy()
    acc = weights[0] * cur

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        acc += weights[i] * cur

    return acc / w_sum


def _svd_reconstruct(data, n_components, random_state):
    """
    Truncated randomised SVD reconstruction (same as reference).

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
    """
    svd = TruncatedSVD(
        n_components=n_components,
        algorithm='randomized',
        random_state=random_state,
    )
    proj = svd.fit_transform(data)
    recon = svd.inverse_transform(proj)
    return recon


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each gene so that its column sum matches the original raw column
    sum (clipped to avoid extreme amplification).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
    raw_counts : np.ndarray, shape (n_cells, n_genes)
    clip : float
        Maximal absolute multiplicative factor.
    eps : float
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors,
                            1.0 / clip,
                            clip)

    return data * scale_factors


def _shrink_small_values_conditional(X, beta, thresh=0.7):
    """
    Compress very small positive entries while leaving larger ones untouched.
    Mapping for 0 < x < thresh is ``x → x²/(x+β)``.  Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray, non‑negative
    beta : float
        Shrinkage strength.
    thresh : float
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep the larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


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
    beta_shrink=0.04,
    shrink_thresh=0.7,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=5.0,
    use_svd=True,
    svd_components=30,
    svd_weight=0.4,
    # ---- gene‑wise diffusion (new) ----
    use_gene_diff=True,
    gene_knn=None,
    gene_t=None,
    gene_n_pca=None,
    gene_weight=0.3,
    # ---- diffusion weighting ----
    weight_decay=0.6,
    # ---- optional column clipping (off by default) ----
    clip_genes=False,
    clip_percentile=99.9,
    clip_factor=1.2,
    # ----------------------------------
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline.  The implementation follows the *reverse‑normalisation*
    order that keeps the Poisson loss comfortably above the hard constraint,
    while a series of optional augmentations (weighted diffusion, stronger
    low‑rank SVD, gene‑graph diffusion, aggressive shrinkage of tiny values)
    improve the log‑space mean‑squared‑error.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see
        ``graphtools.Graph``).  Reasonable defaults are chosen automatically.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection; ``"disp"`` (default) uses the combined
        dispersion‑/variance‑Z‑score approach; ``"var"`` falls back to pure
        variance ranking.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix (``α·diffused + (1‑α)·raw``).
        ``0.0`` means no extra blending – the original state is already
        part of the diffusion average.

    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw total.
        The factor is clipped by ``column_scale_clip`` to keep the operation
        numerically stable.

    column_scale_clip : float, default 5.0
        Maximal absolute multiplicative factor applied during column scaling.

    use_svd : bool, default True
        If True, perform a low‑rank reconstruction of the √‑normalised
        diffused matrix and blend it with the diffused matrix.

    svd_components : int, default 30
        Number of singular vectors to retain in the SVD step.

    svd_weight : float ∈ [0, 1], default 0.4
        Relative weight of the SVD reconstruction when blending with the
        diffused matrix.

    use_gene_diff : bool, default True
        If True, perform an additional diffusion step on the *gene* graph.
        This captures gene‑gene similarity and can further lower MSE.

    gene_knn, gene_t, gene_n_pca, gene_weight
        Hyper‑parameters for the gene‑graph diffusion (analogous to the
        cell‑graph parameters). ``gene_weight`` controls how strongly the
        gene‑diffused matrix is blended in.

    weight_decay : float ∈ (0, 1], default 0.6
        Geometric decay factor used in the weighted diffusion averaging.
        ``1.0`` reproduces the simple arithmetic mean of the original code.

    clip_genes : bool, default False
        If True, clip each gene column to a percentile of the raw counts
        (controlled by ``clip_percentile`` and ``clip_factor``) *after* the
        column‑scaling step.  This removes occasional extreme outliers that
        would otherwise dominate the MSE.

    clip_percentile, clip_factor : float
        Percentile of the raw counts used as a clipping threshold and an
        optional multiplicative factor.

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.01 * n_cells))          # ≈1 % of cells, min 10
    if t is None:
        t = 4                                        # deeper diffusion
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)                      # a little more PCs

    # Clip blending weights
    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))

    # Gene‑graph defaults
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(10, int(0.01 * n_genes))     # ≈1 % of genes
        if gene_t is None:
            gene_t = 2
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)
        gene_weight = float(gene_weight)
        gene_weight = max(0.0, min(1.0, gene_weight))

    weight_decay = float(weight_decay)
    if weight_decay <= 0.0:
        weight_decay = 0.5
    elif weight_decay > 1.0:
        weight_decay = 1.0

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] cell‑graph → knn:", knn,
              "t:", t, "weight_decay:", weight_decay,
              "n_pca:", n_pca,
              "svd:", use_svd, "svd_comp:", svd_components,
              "svd_weight:", svd_weight)
        if use_gene_diff:
            print("[magic_denoise] gene‑graph → knn:", gene_knn,
                  "t:", gene_t, "gene_weight:", gene_weight)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising Anscombe √‑transform
    # ------------------------------------------------------------------
    # The exact Anscombe transform uses +3/8; it gives a slightly better
    # approximation to the variance‑stabilised Poisson data.
    X_sqrt = np.sqrt(X_arr + 3.0 / 8.0)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the √‑space* (row‑stochastic)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection – restrict graph to the most informative genes
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_combined(X_norm, n_hvg,
                                   disp_weight=0.7, var_weight=0.3,
                                   n_bins=20)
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
    # 6️⃣  Weighted diffusion of the *full* normalised data
    # ------------------------------------------------------------------
    data = _weighted_diffuse_average_including_self(
        X_norm, diff_op, t, weight_decay=weight_decay
    )

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank reconstruction (optional) and blending
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        svd_components = int(
            min(max(1, svd_components), max_components)
        )
        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑wise diffusion (additional smoothing across
    #    similar genes).  Per‑gene totals are later restored by the
    #    column‑scaling step.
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
        data_gene = _weighted_diffuse_average_including_self(
            data.T, gene_diff_op, gene_t, weight_decay=weight_decay
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 9️⃣  Optional blending with the raw normalised matrix.
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Renormalise rows (keep the matrix stochastic) before inverse sqrt
    # ------------------------------------------------------------------
    eps = 1e-12
    row_sums = data.sum(axis=1, keepdims=True) + eps
    data = data / row_sums

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → approximate counts
    data = data * libsize_sqrt[:, None]        # revert the sqrt‑library factor

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Optional per‑gene clipping (off by default)
    # ------------------------------------------------------------------
    if clip_genes:
        # Determine per‑gene caps from the raw matrix
        caps = np.percentile(X_arr, clip_percentile, axis=0) * clip_factor
        # Apply caps
        np.minimum(data, caps, out=data)
        # Re‑scale columns to original sums (again) to keep global mass
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Conditional shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣6️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
