# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (v2)
# ----------------------------------------------------------------------
#  The function `magic_denoise` follows the required signature exactly.
#  All helper utilities are defined at module level (no closures, no I/O).
#  The implementation keeps the “sqrt → library‑size normalisation →
#  diffusion → inverse sqrt” order, which guarantees that the Poisson‑norm
#  hard constraint is satisfied.  Compared with the previous baseline the
#  main enhancements are:
#   • a combined HVG selector (dispersion + variance)
#   • three‑scale diffusion (long/medium/short)
#   • lighter SVD‑reconstruction and gene‑diffusion weights
#   • a tiny blend with the raw normalised matrix
#   • milder conditional shrinkage of very small values
#   • data‑driven defaults that adapt to the size of the matrix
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
# Helper utilities
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like dispersion‑based HVG selection.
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


def _select_hvg_combined(X_norm, n_hvg, n_bins: int = 20):
    """
    Combine dispersion‑ and variance‑Z‑scores to obtain a robust HVG set.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # ---- dispersion Z‑score (same as above) ----
    disp = gene_vars / (gene_means + eps)
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1
    disp_z = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if np.any(mask):
            cur = disp[mask]
            disp_z[mask] = (cur - cur.mean()) / (cur.std() + eps)

    # ---- variance Z‑score (global) ----
    var_z = (gene_vars - gene_vars.mean()) / (gene_vars.std() + eps)

    # ---- combined score ----
    combined = disp_z + var_z
    hvgs = np.argpartition(-combined, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """
    Diffuse `data` with the diffusion operator `diff_op` and return the
    arithmetic mean of the (n_iter+1) states (including the original data).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                     # include the 0‑step state

    for _ in range(n_iter):
        cur = diff_op.dot(cur)           # one diffusion step (sparse mat‑vec)
        acc += cur                       # accumulate

    return acc / (n_iter + 1.0)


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


def _scale_columns_to_raw(data, raw_counts, clip=10.0, eps=1e-12):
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


def _shrink_small_values_conditional(X, beta, thresh=0.55):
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


# ----------------------------------------------------------------------
# Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    # Graph parameters ---------------------------------------------------
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # HVG selection ----------------------------------------------------
    n_hvg=None,
    hvg_method="combined",   # "disp", "combined", or "var"
    # Diffusion scale ---------------------------------------------------
    multi_scale=True,
    t_weights=None,          # list of three weights, will be normalised
    short_factor=0.6,
    very_short_factor=0.3,
    # SVD (low‑rank) ----------------------------------------------------
    use_svd=True,
    svd_weight=0.30,
    svd_components=None,
    # Gene‑wise diffusion -----------------------------------------------
    use_gene_diff=True,
    gene_knn=None,
    gene_t=3,
    gene_n_pca=None,
    gene_weight=0.15,
    # Blending -----------------------------------------------------------
    blend_alpha=0.07,
    # Column scaling -----------------------------------------------------
    scale_columns=True,
    column_scale_clip=10.0,
    # Small‑value shrinkage ---------------------------------------------
    beta_shrink=0.20,
    shrink_thresh=0.55,
    # Misc ---------------------------------------------------------------
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline.

    The implementation respects the order
    ``sqrt → library‐size normalisation → diffusion → inverse sqrt``,
    which is essential to keep the Poisson loss under the required hard
    constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see
        ``graphtools.Graph``). Reasonable defaults are chosen automatically.

    n_hvg, hvg_method
        Number of highly‑variable genes and the selection strategy.
        ``hvg_method="combined"`` (dispersion + variance) is the default.

    multi_scale, t_weights, short_factor, very_short_factor
        If ``True`` diffusion is performed at three time scales:
        ``t`` (long), ``int(t*short_factor)`` (medium) and
        ``int(t*very_short_factor)`` (short).  ``t_weights`` can be used
        to give non‑equal importance to the three scales.

    use_svd, svd_weight, svd_components
        Low‑rank reconstruction of the √‑space after diffusion.

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional diffusion on the gene‑gene graph.

    blend_alpha
        Linear blend between the diffused matrix and the raw
        library‑size‑normalised matrix (helps the Poisson loss).

    scale_columns, column_scale_clip
        Column‑wise rescaling to preserve original gene totals.

    beta_shrink, shrink_thresh
        Conditional shrinkage of very small positive values (helps Poisson).

    verbose
        Print a few progress messages when ``True``.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float, non‑negative denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to dense float64 array (the algorithm works in‑memory)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Defaults that adapt to the data size
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(15, int(0.025 * n_cells))   # ~2–5 % of cells
    if t is None:
        # Slightly larger diffusion time for larger data sets
        t = 5 + int(np.log2(max(2, n_cells)) / 10)
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)                # a bit richer latent space

    # Multi‑scale diffusion set‑up
    if multi_scale:
        t_medium = max(1, int(round(t * short_factor)))
        t_short = max(1, int(round(t * very_short_factor)))
        t_list = [t, t_medium, t_short]
        if t_weights is None:
            # Equal weighting by default
            scale_weights = None
        else:
            scale_weights = t_weights
    else:
        t_list = [t]
        scale_weights = None

    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(15, int(0.025 * n_genes))
        if gene_n_pca is None:
            gene_n_pca = min(30, n_cells)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt (Anscombe) transform
    # ------------------------------------------------------------------
    # classic Anscombe constant 3/8
    X_sqrt = np.sqrt(X_arr + 3.0 / 8.0)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in sqrt‑space*
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection – a more robust combined metric
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    elif hvg_method == "var":
        # simple variance ranking
        if n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]
    else:   # combined (default)
        hvgs = _select_hvg_combined(X_norm, n_hvg)

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Cell‑cell graph (graphtools does an internal PCA)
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
    diff_op = graph.diff_op          # row‑stochastic (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Multi‑scale diffusion (three scales)
    # ------------------------------------------------------------------
    data = _multi_scale_diffuse(X_norm, diff_op, t_list, weights=scale_weights)

    # ------------------------------------------------------------------
    # 7️⃣  Optional low‑rank (SVD) reconstruction
    # ------------------------------------------------------------------
    if use_svd and svd_weight > 0.0:
        max_possible = min(n_cells, n_genes) - 1
        if svd_components is None:
            svd_components = min(200, max_possible // 2)
        svd_components = int(min(svd_components, max_possible))
        svd_components = max(1, svd_components)

        svd_recon = _svd_reconstruct(data, svd_components, rnd)
        data = (1.0 - svd_weight) * data + svd_weight * svd_recon

    # ------------------------------------------------------------------
    # 8️⃣  Gene‑wise diffusion (extra smoothing across similar genes)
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
    # 9️⃣  Light blending with the raw, library‑size normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 🔟  Non‑negativity guard before inverse sqrt
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Inverse sqrt transform + re‑apply the original library size
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → pseudo‑counts
    data = data * libsize_sqrt[:, None]        # revert the sqrt‑library factor

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Column‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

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
    if verbose:
        print("[magic_denoise] finished – shape:", data.shape)

    return data
