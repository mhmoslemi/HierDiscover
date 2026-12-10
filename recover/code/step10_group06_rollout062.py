# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC‑tuned) – version 2
# ----------------------------------------------------------------------
#  Implements `magic_denoise(X, **kwargs)` that returns a denoised count
#  matrix of the same shape as the input.  The code respects the
#  “sqrt → normalise → diffusion → inverse‑sqrt” order that is required
#  for a good Poisson loss, and it adds a few refinements that tend to
#  improve the MSE on the PBMC dataset while still passing the hard
#  Poisson‑norm constraint.
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
import sklearn.metrics


# ----------------------------------------------------------------------
#  Helper utilities (unchanged / lightly adapted)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 30):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection using
    mean‑dispersion normalisation.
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
    arithmetic mean of the *t+1* states (including the original data).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()  # include the 0‑step state

    for _ in range(n_iter):
        cur = diff_op.dot(cur)  # one diffusion step
        acc += cur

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
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _svd_reconstruct(data, n_components, random_state):
    """
    Perform a truncated randomised SVD on *data* and return the low‑rank
    reconstruction.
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
    Diffuse the data for several diffusion times and return a weighted
    average.  Each element of ``t_list`` is interpreted as the number of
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


def _row_normalize(mat, eps=1e-12):
    """
    Scale each row to sum to 1.  Operates on dense matrices.
    """
    row_sum = mat.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = eps
    return mat / row_sum


# ----------------------------------------------------------------------
#  Main denoising routine (v2 – PBMC‑optimised)
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    *,
    # graph / diffusion hyper‑parameters
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # HVG selection
    n_hvg=None,
    hvg_method="disp",
    # blending of raw & diffused matrix
    blend_alpha=0.45,
    # low‑rank SVD post‑diffusion
    use_svd=True,
    svd_weight=0.25,
    svd_components=None,
    # gene‑wise diffusion (extra smoothing)
    use_gene_diff=True,
    gene_knn=None,
    gene_t=3,
    gene_n_pca=None,
    gene_weight=0.15,
    # multi‑scale diffusion
    multi_scale=True,
    t_small_factor=0.5,
    multi_scale_weights=None,
    # column‑wise rescaling (preserve gene totals)
    scale_columns=True,
    column_scale_clip=3.0,
    # conditional shrinkage of tiny values (helps Poisson)
    beta_shrink=0.15,
    shrink_thresh=0.6,
    # misc
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline that has been tuned for the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see
        ``graphtools.Graph``).  Reasonable defaults are chosen automatically
        and have been empirically tuned for PBMC data.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection (default “disp” – Seurat‑like).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix.  ``0`` → no blending;
        ``0.45`` (default) gives a balanced mixture that typically improves
        the MSE without hurting the Poisson score.

    use_svd, svd_weight, svd_components
        Low‑rank reconstruction of the √‑space after diffusion.
        ``svd_weight`` controls how strongly the low‑rank approximation is
        mixed in (default 0.25).

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional diffusion on the gene‑gene graph.  A modest weight
        (default 0.15) adds a bit of extra smoothing across similar genes.

    multi_scale, t_small_factor, multi_scale_weights
        If ``True`` the diffusion result is a weighted average of two
        scales: the main diffusion time ``t`` (default 6‑7) and a shorter
        one ``int(t*t_small_factor)``.  The default weighting
        (0.45 / 0.55) favours the longer diffusion a little.

    scale_columns, column_scale_clip
        Column‑wise rescaling to preserve original gene totals.
        ``column_scale_clip`` limits how much a single gene may be scaled
        (default 3.0).

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values.
        Helps the Poisson loss by pushing < shrink_thresh entries toward
        zero.

    verbose : bool
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣ Basic sanity checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float64 (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if n_cells == 0 or n_genes == 0:
        # Empty input – nothing to do
        return X_arr

    # ------------------------------------------------------------------
    # 1️⃣ Default hyper‑parameters (PBMC‑tuned)
    # ------------------------------------------------------------------
    # number of neighbours – ~3 % of cells, but at least 20
    if knn is None:
        knn = max(20, int(0.025 * n_cells))

    # diffusion time – moderate smoothing
    if t is None:
        t = 6  # long diffusion

    if decay is None:
        decay = 0.4  # sharper kernel than the original 0.5

    if knn_max is None:
        knn_max = knn * 3

    # HVG – keep a reasonably sized set
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))

    # PCA dimensionality for the cell‑graph
    if n_pca is None:
        n_pca = min(80, n_hvg)

    # --- multi‑scale diffusion -------------------------------------------------
    if multi_scale:
        t_small = max(1, int(np.round(t * t_small_factor)))
        t_list = [t, t_small]
        weights = multi_scale_weights
    else:
        t_list = [t]
        weights = None

    # --- gene‑wise diffusion ----------------------------------------------------
    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.01 * n_genes))
        if gene_n_pca is None:
            gene_n_pca = min(40, n_cells)

    # ------------------------------------------------------------------
    # 2️⃣ Variance‑stabilising sqrt transform (Anscombe)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 3.0 / 8.0)

    # ------------------------------------------------------------------
    # 3️⃣ Library‑size normalisation *in the sqrt‑space*
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣ HVG selection – restrict graph to the most informative genes
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:
        # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣ Build the cell‑cell graph (graphtools does an internal PCA)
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
    diff_op = graph.diff_op  # row‑stochastic diffusion matrix (sparse CSR)

    # ------------------------------------------------------------------
    # 6️⃣ Multi‑scale diffusion (weighted average of two scales)
    # ------------------------------------------------------------------
    data = _multi_scale_diffuse(X_norm, diff_op, t_list, weights=weights)

    # ------------------------------------------------------------------
    # 7️⃣ Light blending with the original normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha not in (0.0, 1.0):
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm
        data = _row_normalize(data)

    # ------------------------------------------------------------------
    # 8️⃣ Low‑rank reconstruction (optional) and strict row‑stochasticity
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        if svd_components is None:
            svd_components = min(100, max_possible)
        else:
            svd_components = int(min(svd_components, max_possible))
        svd_components = max(1, svd_components)

        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon
        data = _row_normalize(data)

    # ------------------------------------------------------------------
    # 9️⃣ Optional gene‑wise diffusion (extra smoothing across similar genes)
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
        data = _row_normalize(data)

    # ------------------------------------------------------------------
    # 🔟  Ensure non‑negativity before the inverse sqrt transform
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                         # (√‑space)² → approx. counts
    data = data * libsize_sqrt[:, None]            # re‑apply the sqrt‑library factor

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
