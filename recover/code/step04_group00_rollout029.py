# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark)
# ----------------------------------------------------------------------
import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.metrics import mean_squared_error

# ----------------------------------------------------------------------
#  Helper functions (top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion.
    Returns column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # raw dispersion
    disp = gene_vars / (gene_means + eps)

    # bin by log‑mean
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

    # Z‑score within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # top‑n_hvg
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average(data, diff_op, n_iter: int):
    """
    Apply the diffusion operator `diff_op` `n_iter` times and return the
    average of the intermediate states (excluding the original matrix).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = np.zeros_like(data)

    for _ in range(n_iter):
        cur = diff_op.dot(cur)
        acc += cur

    return acc / n_iter


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    For 0 < x < thresh apply the mapping x → x²/(x+β); zeros stay zero,
    values ≥ thresh are unchanged.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)
    large_mask = pos_mask & (~small_mask)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger values unchanged
    out[large_mask] = X[large_mask]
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
    beta_shrink=0.06,
    shrink_thresh=0.8,
    blend_alpha=0.85,
    scale_columns=False,
    column_scale_clip=10.0,
    row_scale_clip=10.0,
    offset=0.5,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.

    The algorithm follows the “reverse‑normalisation” philosophy:
    1️⃣  √‑Anscombe variance‑stabilising transform (offset ≈ 0.5).  
    2️⃣  Library‑size normalisation **in the √‑space** (row‑sums = 1).  
    3️⃣  Build a k‑NN graph on a set of HVGs.  
    4️⃣  Diffuse the *full* normalised matrix and average the intermediate
        states (multi‑scale diffusion).  
    5️⃣  Blend the diffused matrix with the raw normalised matrix to avoid
        over‑smoothing.  
    6️⃣  Invert the √‑transform **exactly** (multiply by the original √‑library
        size *before* squaring, then subtract the offset).  
    7️⃣  Re‑scale each cell back to its original raw library size (clipped).  
    8️⃣  Optional gene‑wise rescaling, conditional shrinkage of tiny values,
        and non‑negativity enforcement.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs : see original
        implementation – they control graph construction and diffusion.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection. ``"disp"`` (default) uses mean‑dispersion;
        ``"var"`` falls back to simple variance ranking.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values (helps
        the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix
        (``α·diffused + (1‑α)·raw``).

    scale_columns : bool, default False
        If True, each gene is rescaled to reproduce its original raw total.
        The factor is clipped by ``column_scale_clip``.

    column_scale_clip : float, default 10.0
        Maximum absolute multiplicative factor applied during column scaling.

    row_scale_clip : float, default 10.0
        Maximum absolute multiplicative factor applied when re‑scaling each
        cell to its original library size.

    offset : float, default 0.5
        Constant added inside the sqrt (Anscombe‑like) transform.

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # --------------------------------------------------------------
    # 0️⃣  Basic sanity checks and defaults
    # --------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Ensure dense float64 representation for the heavy maths
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    if knn is None:
        knn = max(5, int(0.01 * n_cells))
    if t is None:
        t = 3
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "hvg_method:", hvg_method)

    # --------------------------------------------------------------
    # 1️⃣  √‑variance‑stabilising (Anscombe‑like) transform
    # --------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + offset)

    # --------------------------------------------------------------
    # 2️⃣  Library‑size normalisation in √‑space (rows sum to 1)
    # --------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # X_norm rows sum to 1, libsize_sqrt is a 1‑d array (sum per cell)

    # --------------------------------------------------------------
    # 3️⃣  HVG selection (only for graph construction)
    # --------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]

    # --------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (graphtools handles internal PCA)
    # --------------------------------------------------------------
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
    diff_op = graph.diff_op  # row‑stochastic transition matrix

    # --------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised data (multi‑scale averaging)
    # --------------------------------------------------------------
    if t > 0:
        data = _diffuse_average(X_norm, diff_op, t)
    else:
        data = X_norm

    # --------------------------------------------------------------
    # 6️⃣  Blend with the raw normalised matrix (prevents over‑smoothing)
    # --------------------------------------------------------------
    if blend_alpha < 1.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # --------------------------------------------------------------
    # 7️⃣  Exact inverse of the √‑Anscombe transform
    # --------------------------------------------------------------
    # Multiply by original √‑library size *before* squaring
    sqrt_counts = scprep.utils.matrix_vector_elementwise_multiply(
        data, libsize_sqrt, axis=0
    )  # shape (cells, genes)

    # Invert the sqrt (subtract the offset after squaring)
    counts = np.square(sqrt_counts) - offset

    # Numerical safety
    np.maximum(counts, 0, out=counts)

    # --------------------------------------------------------------
    # 8️⃣  Re‑scale each cell to its original raw library size
    # --------------------------------------------------------------
    raw_libsize = X_arr.sum(axis=1)                     # original totals per cell
    denoised_libsize = counts.sum(axis=1)               # current totals per cell
    eps = 1e-12
    row_factors = raw_libsize / (denoised_libsize + eps)
    # Clip extreme corrections to avoid amplifying noise
    row_factors = np.clip(row_factors, 1.0 / row_scale_clip, row_scale_clip)
    counts = scprep.utils.matrix_vector_elementwise_multiply(
        counts, row_factors, axis=0
    )

    # --------------------------------------------------------------
    # 9️⃣  Optional gene‑wise scaling to preserve original gene totals
    # --------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)
        den_gene_sum = counts.sum(axis=0)
        col_factors = raw_gene_sum / (den_gene_sum + eps)
        col_factors = np.clip(col_factors, 1.0 / column_scale_clip, column_scale_clip)
        counts = counts * col_factors  # broadcasting over rows

    # --------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small positive entries
    # --------------------------------------------------------------
    if beta_shrink > 0:
        counts = _shrink_small_values_conditional(
            counts, beta=beta_shrink, thresh=shrink_thresh
        )

    # --------------------------------------------------------------
    # 🔚  Final safety – enforce non‑negativity and return
    # --------------------------------------------------------------
    np.maximum(counts, 0, out=counts)
    return counts
