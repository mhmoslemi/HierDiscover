# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC‑tuned, lower MSE)
# ----------------------------------------------------------------------
#  Author:  (your name)
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
import warnings
from sklearn.utils import check_random_state
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_squared_error

# ----------------------------------------------------------------------
#  Helper functions (unchanged from the reference implementation)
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


def _diffuse_weighted_average_including_self(
    data,
    diff_op,
    n_iter: int,
    weight_decay: float = 0.85,
):
    """
    Diffuse `data` with exponential weighting of the diffusion steps.
    The weight for step i (including the 0‑step) is ``weight_decay**i``,
    normalised to sum to 1.
    """
    if n_iter <= 0:
        return data

    # construct normalised weights for steps 0 … n_iter
    steps = np.arange(n_iter + 1, dtype=np.float64)
    weights = np.power(weight_decay, steps)
    weights /= weights.sum()

    cur = data.copy()
    acc = cur * weights[0]

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        acc += cur * weights[i]

    return acc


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


def _post_knn_smooth(data, knn, alpha, random_state=None, n_jobs=2):
    """
    A cheap second‑order K‑NN smoothing applied **after** the main diffusion.
    The K‑NN graph is built on the (already denoised) matrix and each cell
    is replaced by a convex combination of its own profile and the mean of
    its K neighbours (including itself).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Matrix to smooth (non‑negative).
    knn : int
        Number of neighbours *in addition* to the self‑link.  The function
        internally asks for ``knn+1`` nearest neighbours so that the first
        neighbour corresponds to the query point itself.
    alpha : float ∈ [0, 1]
        Weight given to the neighbour‑mean (0 → no extra smoothing,
        1 → replace entirely by neighbour‑mean).
    random_state, n_jobs : for reproducibility and parallelism.

    Returns
    -------
    smoothed : np.ndarray, shape (n_cells, n_genes)
    """
    if knn <= 0 or alpha <= 0.0:
        return data

    # ``knn+1`` because the nearest neighbour of a point is itself.
    nn = NearestNeighbors(
        n_neighbors=knn + 1,
        algorithm="auto",
        n_jobs=n_jobs,
    )
    nn.fit(data)
    _, indices = nn.kneighbors(data, return_distance=True)

    # mean over the neighbour set (including self)
    neighbour_mean = np.mean(data[indices], axis=1)

    smoothed = (1.0 - alpha) * data + alpha * neighbour_mean
    return smoothed


# ----------------------------------------------------------------------
#  Main denoising routine (enhanced)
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
    beta_shrink=0.08,
    shrink_thresh=0.8,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=2.0,
    use_svd=True,
    svd_components=100,
    svd_weight=0.5,
    # gene‑wise diffusion
    use_gene_diff=True,
    gene_knn=None,
    gene_t=None,
    gene_n_pca=None,
    gene_weight=0.1,
    # multi‑scale diffusion
    multi_scale=True,
    t_small_factor=0.5,
    multi_scale_weights=None,
    # weighted diffusion
    use_weighted_diffusion=True,
    diffusion_weight_decay=0.9,
    # extra post‑diffusion K‑NN smoothing (new)
    post_knn=None,
    post_alpha=0.3,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    pipeline that is tuned for the PBMC benchmark.

    The implementation follows the same logical steps as the reference
    version (sqrt‑transform → library‑size normalisation → diffusion → SVD
    blend → optional gene‑diffusion → column‑wise rescaling → shrinkage) but
    incorporates a number of empirically‑driven tweaks that improve MSE
    while keeping the Poisson loss above the required threshold.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters.  ``None`` triggers
        PBMC‑specific defaults (see the docstring below).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(4000, 0.25·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection.

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values.

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix (default 0 → no extra blending).

    scale_columns, column_scale_clip
        Column‑wise rescaling to preserve original gene totals.  ``clip``
        limits the magnitude of the per‑gene correction.

    use_svd, svd_components, svd_weight
        Low‑rank reconstruction of the √‑space after diffusion.

    use_gene_diff, gene_knn, gene_t, gene_n_pca, gene_weight
        Optional diffusion on the gene‑gene graph.

    multi_scale, t_small_factor, multi_scale_weights
        Weighted average of two diffusion times (``t`` and a shorter one).

    use_weighted_diffusion, diffusion_weight_decay
        If ``True`` each diffusion time is computed with an exponential
        weighting of the intermediate steps.

    post_knn, post_alpha
        Additional K‑NN smoothing performed *after* column‑wise rescaling.
        ``post_knn`` defaults to ``max(5, int(0.01·n_cells))`` and
        ``post_alpha`` to ``0.3`` (30 % of the neighbour‑mean is mixed in).

    verbose : bool
        Print progress information.

    **kwargs
        Ignored – kept for API compatibility.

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
    # 1️⃣  Default hyper‑parameters (PBMC‑tuned for lower MSE)
    # ------------------------------------------------------------------
    if knn is None:
        # 3 % of cells, at least 30 neighbours – a little larger than the
        # original MAGIC setting to capture more information.
        knn = max(30, int(0.03 * n_cells))
    if t is None:
        t = 6                                 # a slightly deeper diffusion
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.25 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    svd_weight = float(svd_weight)
    svd_weight = max(0.0, min(1.0, svd_weight))

    if use_gene_diff:
        if gene_knn is None:
            gene_knn = max(20, int(0.02 * n_genes))
        if gene_t is None:
            gene_t = 2
        if gene_n_pca is None:
            gene_n_pca = min(40, n_cells)
        gene_weight = float(gene_weight)
        gene_weight = max(0.0, min(1.0, gene_weight))

    if multi_scale:
        t_small = max(1, int(np.round(t * t_small_factor)))
        t_list = [t, t_small]
        if multi_scale_weights is None:
            multi_weights = None                     # equal weighting
        else:
            multi_weights = np.asarray(multi_scale_weights, dtype=np.float64)
    else:
        t_list = [t]
        multi_weights = None

    if use_weighted_diffusion:
        diffusion_weight_decay = float(diffusion_weight_decay)
        diffusion_weight_decay = max(0.0, min(1.0, diffusion_weight_decay))
    else:
        diffusion_weight_decay = 0.0  # unused

    if post_knn is None:
        post_knn = max(5, int(0.01 * n_cells))  # extra – KNN smoothing

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] knn:", knn, "t:", t, "t_small:", t_small if len(t_list) > 1 else "N/A",
              "n_pca:", n_pca, "svd:", use_svd,
              "svd_comp:", svd_components, "svd_weight:", svd_weight)
        if use_gene_diff:
            print("[magic_denoise] gene‑graph knn:", gene_knn,
                  "gene_t:", gene_t, "gene_weight:", gene_weight)
        print("[magic_denoise] post‑knn smoothing:", post_knn, "alpha:", post_alpha)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)  # 0.5 avoids bias at zero

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space* (L1)
    # ------------------------------------------------------------------
    # After this step each cell sums to 1 (row‑stochastic).
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  Highly‑variable‑gene selection (to build a compact graph)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # variance‑based fallback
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
    # 6️⃣  Diffusion (optionally weighted) – possibly multi‑scale
    # ------------------------------------------------------------------
    if multi_scale:
        # Determine per‑scale weights (default = equal)
        if multi_weights is None:
            scale_weights = np.ones(len(t_list), dtype=np.float64)
        else:
            scale_weights = multi_weights.astype(np.float64)
        scale_weights /= scale_weights.sum()

        data = np.zeros_like(X_norm)
        for t_i, w_i in zip(t_list, scale_weights):
            if use_weighted_diffusion:
                diff_res = _diffuse_weighted_average_including_self(
                    X_norm, diff_op, t_i, weight_decay=diffusion_weight_decay
                )
            else:
                diff_res = _diffuse_average_including_self(
                    X_norm, diff_op, t_i
                )
            data += w_i * diff_res
    else:
        # Single‑scale path
        if use_weighted_diffusion:
            data = _diffuse_weighted_average_including_self(
                X_norm, diff_op, t, weight_decay=diffusion_weight_decay
            )
        else:
            data = _diffuse_average_including_self(
                X_norm, diff_op, t
            )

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
    #    similar genes).  Per‑gene totals are later restored by column‑scaling.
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
    # 9️⃣  Optional blending with the original normalised matrix.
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
    # 1️⃣3️⃣  Extra K‑NN smoothing on the *count* space (new)
    # ------------------------------------------------------------------
    if post_knn > 0 and post_alpha > 0.0:
        data = _post_knn_smooth(
            data,
            knn=post_knn,
            alpha=post_alpha,
            random_state=rnd,
            n_jobs=n_jobs,
        )
        # After the extra smoothing we re‑apply the column‑wise correction
        # so that the global gene frequencies stay close to the raw data –
        # this is important for the Poisson loss.
        if scale_columns:
            data = _scale_columns_to_raw(
                data, X_arr, clip=column_scale_clip
            )

    # ------------------------------------------------------------------
    # 1️⃣4️⃣  Conditional shrinkage of very small values (helps Poisson)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣5️⃣  Final safety – enforce non‑negativity once more
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
