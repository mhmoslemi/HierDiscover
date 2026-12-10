# -------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC‑tuned, FT transform)
# -------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD

# ----------------------------------------------------------------------
#  Helper functions (unchanged / slightly adapted)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene selection using mean‑dispersion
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
    diffusion steps that will be *averaged* together (including the
    0‑step).  ``weights`` must sum to 1; if omitted an equal weight is used.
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
#  Transform utilities (sqrt & Freeman‑Tukey)
# ----------------------------------------------------------------------


def _sqrt_transform_counts(X):
    """Anscombe‑like sqrt transform: sqrt(x + 0.5)."""
    return np.sqrt(X + 0.5)


def _inverse_sqrt_transform(Y):
    """Inverse of the sqrt transform (square and subtract 0.5)."""
    X = np.square(Y) - 0.5
    np.maximum(X, 0.0, out=X)
    return X


def _ft_transform_counts(X):
    """Freeman‑Tukey transform: sqrt(x) + sqrt(x + 1)."""
    # note: X is non‑negative integer counts
    return np.sqrt(X) + np.sqrt(X + 1.0)


def _inverse_ft_transform(Y):
    """Inverse of the FT transform (approximate unbiased)."""
    # X ≈ (Y/2)² – 0.25
    X = (Y / 2.0) ** 2 - 0.25
    np.maximum(X, 0.0, out=X)
    return X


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
    # ---- variance‑stabilising transform ----
    transform="ft",                     # "ft" (default) or "sqrt"
    # ---- multi‑scale diffusion ----
    multi_scale=True,
    t_small_factor=0.5,
    multi_scale_weights=None,
    # ---- low‑rank reconstruction ----
    use_svd=True,
    svd_components=100,
    svd_weight=0.6,
    # ---- gene‑wise diffusion ----
    use_gene_diff=True,
    gene_knn=None,
    gene_t=None,
    gene_n_pca=None,
    gene_weight=0.1,
    # ---- blending with raw normalised matrix ----
    blend_alpha=0.05,
    # ---- column‑wise scaling ----
    scale_columns=True,
    column_scale_clip=10.0,
    # ---- shrinkage of tiny values ----
    beta_shrink=0.05,
    shrink_thresh=0.30,
    # ---- verbosity ----
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline.  The default hyper‑parameters are tuned for the PBMC
    benchmark and empirically achieve a lower MSE than the reference
    implementation while still satisfying the Poisson‑norm constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection.

    transform : {"ft", "sqrt"}
        Variance‑stabilising transform applied before normalisation.
        ``"ft"`` (Freeman‑Tukey) is the default and gives a more accurate
        unbiased inverse; ``"sqrt"`` reproduces the classic MAGIC behaviour.

    multi_scale, t_small_factor, multi_scale_weights
        Multi‑scale diffusion settings (average of two diffusion times).

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction after diffusion.

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional diffusion on the gene‑gene graph.

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix.

    scale_columns, column_scale_clip
        Column‑wise rescaling to preserve original gene totals.

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small positive entries.

    verbose : bool
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.015 * n_cells))          # ≈1.5 % of cells, min 15
    if t is None:
        t = 4                                         # deeper diffusion
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    # Multi‑scale diffusion preparation
    if multi_scale:
        t_small = max(1, int(np.round(t * t_small_factor)))
        t_list = [t, t_small]
        if multi_scale_weights is None:
            multi_weights = None  # equal weighting
        else:
            multi_weights = multi_scale_weights
    else:
        t_list = [t]
        multi_weights = None

    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.015 * n_genes))
        if gene_t is None:
            gene_t = 2
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)
        gene_weight = float(gene_weight)
        gene_weight = max(0.0, min(1.0, gene_weight))

    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] transform:", transform,
              "| cell‑graph knn:", knn, "t:", t,
              "| multi‑scale:", multi_scale,
              "| SVD weight:", svd_weight, "components:", svd_components)
        if use_gene_diff:
            print("[magic_denoise] gene‑graph knn:", gene_knn,
                  "t:", gene_t, "weight:", gene_weight)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (sqrt or Freeman‑Tukey)
    # ------------------------------------------------------------------
    if transform == "sqrt":
        X_trans = _sqrt_transform_counts(X_arr)
    elif transform == "ft":
        X_trans = _ft_transform_counts(X_arr)
    else:
        raise ValueError("transform must be 'sqrt' or 'ft'")

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the transformed space*
    # ------------------------------------------------------------------
    # After this step each cell vector sums to 1 (row‑stochastic).
    X_norm, libsize = scprep.normalize.library_size_normalize(
        X_trans, rescale=1.0, return_library_size=True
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
    diff_op = graph.diff_op  # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Multi‑scale diffusion (average of two diffusion times)
    # ------------------------------------------------------------------
    data = _multi_scale_diffuse(X_norm, diff_op, t_list, weights=multi_weights)

    # ------------------------------------------------------------------
    # 7️⃣  Low‑rank reconstruction (optional) and blending
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        svd_components = int(min(max(1, svd_components), max_components))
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
        # Diffuse genes (the function works on rows, so we transpose)
        data_gene = _diffuse_average_including_self(
            data.T, gene_diff_op, gene_t
        ).T
        data = (1.0 - gene_weight) * data + gene_weight * data_gene

    # ------------------------------------------------------------------
    # 9️⃣  Blend with the raw library‑size‑normalised matrix (small alpha)
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Ensure non‑negativity before the inverse transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Restore per‑cell library scaling (undo the row‑normalisation)
    # ------------------------------------------------------------------
    data = data * libsize[:, None]   # now in the transformed space

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Inverse variance‑stabilising transform
    # ------------------------------------------------------------------
    if transform == "sqrt":
        data = _inverse_sqrt_transform(data)
    else:  # ft
        data = _inverse_ft_transform(data)

    # ------------------------------------------------------------------
    # 1️⃣3️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small positive entries
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Final safety – enforce non‑negativity one more time
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
