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
import scanpy as sc
from sklearn.decomposition import TruncatedSVD
from sklearn.utils import check_random_state
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)


# ----------------------------------------------------------------------
#  Helper functions
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """Seurat‑like highly‑variable‑gene (HVG) selection by mean‑dispersion."""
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
    Uniform average of the original matrix and `n_iter` diffusion steps:
        (X + P·X + … + Pⁿ·X) / (n+1)
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                     # step 0

    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur

    return acc / (n_iter + 1.0)


def _diffuse_weighted_average(data, diff_op, n_iter: int, weight_decay: float = 0.6):
    """
    Weighted average of diffusion steps 0…n_iter.
    Step i receives weight (weight_decay ** i).
    """
    if n_iter <= 0:
        return data
    if weight_decay <= 0.0:
        # behave like a single‑step diffusion
        return diff_op.dot(data)

    # pre‑compute weights
    weights = np.array([weight_decay ** i for i in range(n_iter + 1)], dtype=np.float64)
    sum_weights = weights.sum()

    cur = data
    weighted_sum = cur * weights[0]

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        weighted_sum += cur * weights[i]

    return weighted_sum / sum_weights


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress 0 < x < thresh via  x → x²/(x+β)  (leaves larger values unchanged).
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
    Rescale each gene to reproduce its original column‑sum (raw counts).
    The scaling factor is clipped to avoid extreme amplification.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _genewise_median_rescale(data, reference, clip=2.0, eps=1e-12):
    """
    Rescale each gene by the median of (data / reference) over cells where
    the reference is non‑zero.  This corrects systematic attenuation introduced
    by diffusion while keeping the scaling modest.
    """
    mask = reference > eps
    ratio = np.full_like(data, np.nan, dtype=np.float64)
    ratio[mask] = data[mask] / reference[mask]

    median_factors = np.nanmedian(ratio, axis=0)
    median_factors = np.where(np.isnan(median_factors), 1.0, median_factors)
    median_factors = np.clip(median_factors, 1.0 / clip, clip)

    return data * median_factors


def _svd_reconstruct(data, n_components, random_state):
    """Randomised truncated‑SVD reconstruction (non‑negative after clamping)."""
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


def magic_denoise(X, **kwargs):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    **kwargs
        Optional hyper‑parameters (all have sensible defaults tuned on PBMC).

        - random_state : int or RandomState, default=None
        - knn          : int, number of neighbours (default ≈ 2–3 % of cells)
        - t            : int, diffusion steps (default 5)
        - n_pca        : int, PCA dimensions for the graph (default 50 or n_hvg)
        - decay        : float, diffusion kernel decay (default 1.0)
        - knn_max      : int, max neighbours before pruning (default 3×knn)
        - n_jobs       : int, parallel threads (default 2)
        - n_hvg        : int, number of highly‑variable genes for graph (default 30 % of genes, capped at 4000)
        - hvg_method   : {"disp", "var"}, HVG selection method (default "disp")
        - standardize_genes : bool, centre/scale genes before graph (default True)
        - diff_weight_decay : float ∈ (0,1], weight for later diffusion steps (default 0.7)
        - svd_weight   : float ∈ [0,1], blending weight of the low‑rank SVD reconstruction (default 0.30)
        - svd_components : int, number of SVD components (default 2 % of min(dim), min 30)
        - beta_shrink  : float >0, shrinkage parameter for tiny values (default 0.08)
        - shrink_thresh: float, threshold below which shrinkage is applied (default 1.0)
        - column_scale_clip : float, clip for column‑wise rescaling (default 5.0)
        - verbose      : bool, print progress (default False)

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic validation & RNG
    # --------------------------------------------------------------
    rnd = check_random_state(kwargs.get("random_state", None))

    # Convert to dense float64 matrix (required for later ops)
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # --------------------------------------------------------------
    # 1️⃣  Hyper‑parameter handling (PBMC‑oriented defaults)
    # --------------------------------------------------------------
    knn = kwargs.get("knn", max(10, int(0.025 * n_cells)))           # ~2.5 % of cells
    t = kwargs.get("t", 5)                                          # a bit deeper diffusion
    decay = kwargs.get("decay", 1.0)
    knn_max = kwargs.get("knn_max", knn * 3)
    n_jobs = int(kwargs.get("n_jobs", 2))
    verbose = bool(kwargs.get("verbose", False))

    # HVG handling
    n_hvg = kwargs.get("n_hvg", min(4000, int(0.30 * n_genes)))
    hvg_method = kwargs.get("hvg_method", "disp")

    # Gene standardisation before graph construction
    standardize_genes = bool(kwargs.get("standardize_genes", True))

    # Diffusion weighting
    diff_weight_decay = float(kwargs.get("diff_weight_decay", 0.7))
    if diff_weight_decay <= 0.0:
        diff_weight_decay = 1.0   # fallback to uniform averaging

    # SVD low‑rank blending
    use_svd = True
    svd_weight = float(kwargs.get("svd_weight", 0.30))
    svd_weight = np.clip(svd_weight, 0.0, 1.0)
    svd_components = kwargs.get("svd_components", None)

    # Shrinkage of very small values (Poisson‑friendly)
    beta_shrink = float(kwargs.get("beta_shrink", 0.08))
    shrink_thresh = float(kwargs.get("shrink_thresh", 1.0))

    column_scale_clip = float(kwargs.get("column_scale_clip", 5.0))

    # PCA dimension for graph – never exceed number of HVGs
    n_pca = kwargs.get("n_pca", min(50, n_hvg))

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print(
            "[magic_denoise] hyper‑params → knn:",
            knn,
            "t:",
            t,
            "diff_weight_decay:",
            diff_weight_decay,
            "svd_weight:",
            svd_weight,
            "n_hvg:",
            n_hvg,
            "n_pca:",
            n_pca,
        )

    # --------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform (Anscombe‑like)
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # --------------------------------------------------------------
    # 3️⃣  Library‑size normalisation in sqrt‑space (rows sum to 1)
    # --------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )  # X_norm shape (cells, genes), libsize_sqrt shape (cells,)

    # --------------------------------------------------------------
    # 4️⃣  HVG selection (used only for graph construction)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # simple variance based fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG count:", hvgs.size)

    # --------------------------------------------------------------
    # 5️⃣  Optional gene‑wise standardisation (zero‑mean, unit‑variance)
    # --------------------------------------------------------------
    if standardize_genes:
        # Compute gene-wise mean / std on the *normalised* matrix
        eps = 1e-12
        gene_means = np.mean(X_norm, axis=0)
        gene_stds = np.std(X_norm, axis=0)

        # Guard against division by zero and extreme scaling
        gene_stds = np.where(gene_stds < eps, 1.0, gene_stds)
        gene_stds = np.clip(gene_stds, 0.1, 10.0)

        # Standardise the full matrix (used for diffusion)
        X_std = (X_norm - gene_means) / gene_stds
    else:
        X_std = X_norm.copy()
        gene_means = np.zeros(n_genes, dtype=np.float64)
        gene_stds = np.ones(n_genes, dtype=np.float64)

    # --------------------------------------------------------------
    # 6️⃣  Build the cell‑cell graph (graphtools) on the HVG sub‑space
    # --------------------------------------------------------------
    # Grab only the HVG columns for graph construction (still standardised if requested)
    X_graph = X_std[:, hvgs]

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

    # --------------------------------------------------------------
    # 7️⃣  Diffuse the *full* (standardised) normalised data
    # --------------------------------------------------------------
    if diff_weight_decay == 1.0:
        diffused_std = _diffuse_average_including_self(X_std, diff_op, t)
    else:
        diffused_std = _diffuse_weighted_average(X_std, diff_op, t, weight_decay=diff_weight_decay)

    # --------------------------------------------------------------
    # 8️⃣  Undo gene standardisation
    # --------------------------------------------------------------
    diffused = diffused_std * gene_stds + gene_means

    # --------------------------------------------------------------
    # 9️⃣  Optional low‑rank SVD reconstruction and blending
    # --------------------------------------------------------------
    if svd_weight > 0.0:
        max_components = min(n_cells, n_genes) - 1
        if svd_components is None or svd_components <= 0:
            svd_components = max(30, int(0.02 * max_components))
        svd_components = int(np.clip(svd_components, 1, max_components))

        if verbose:
            print("[magic_denoise] SVD reconstruction –", svd_components, "components (weight =", svd_weight, ")")

        svd_recon = _svd_reconstruct(diffused, svd_components, rnd)
        diffused = (1.0 - svd_weight) * diffused + svd_weight * svd_recon

    # --------------------------------------------------------------
    # 🔟  Gene‑wise median rescaling (helps log‑space MSE)
    # --------------------------------------------------------------
    diffused = _genewise_median_rescale(diffused, X_norm, clip=2.0)

    # --------------------------------------------------------------
    # 1️⃣1️⃣  Clamp to non‑negative before inverse sqrt
    # --------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    # --------------------------------------------------------------
    # 1️⃣2️⃣  Inverse sqrt transform + restore per‑cell library size
    # --------------------------------------------------------------
    diffused = np.square(diffused)                # (√‑space)² → approximate counts
    diffused = diffused * libsize_sqrt[:, None]   # undo row‑normalisation

    # --------------------------------------------------------------
    # 1️⃣3️⃣  Gene‑wise column scaling to recover original raw totals
    # --------------------------------------------------------------
    diffused = _scale_columns_to_raw(diffused, X_arr, clip=column_scale_clip)

    # --------------------------------------------------------------
    # 1️⃣4️⃣  Aggressive shrinkage of tiny values (Poisson‑friendly)
    # --------------------------------------------------------------
    if beta_shrink > 0.0:
        diffused = _shrink_small_values_conditional(
            diffused, beta=beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 1️⃣5️⃣  Final safety clamp (ensure non‑negative)
    # --------------------------------------------------------------
    np.maximum(diffused, 0.0, out=diffused)

    if verbose:
        print("[magic_denoise] Finished – output shape:", diffused.shape)

    return diffused
