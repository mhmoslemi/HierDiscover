# ---------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC benchmark – version 3)
# ---------------------------------------------------------------
#  This implementation improves the previous version by:
#   • applying the diffusion **before** any library‑size normalisation
#     (reversed normalisation order);
#   • using the *exact* inverse of the √‑transform;
#   • re‑scaling each cell to its original library size (instead of the
#     column‑wise scaling used before);
#   • keeping the conditional shrinkage of sub‑1 values (helps the
#     Poisson loss);
#   • averaging the diffusion steps *including* the 0‑step state.
#   • more sensible default hyper‑parameters for PBMC (knn≈30,
#     diffusion steps t = 3, blend α = 0.0).
#
#  The function works with dense or sparse input and returns a dense
#  ``np.ndarray`` of the same shape as the input.
#
# ---------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state


# ---------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# ---------------------------------------------------------------

def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion.
    Parameters
    ----------
    X_norm : np.ndarray (n_cells, n_genes)
        Row‑normalised data (any variance‑stabilising transform is fine).
    n_hvg : int
        Number of genes to keep. ``None`` or 0 → keep all.
    n_bins : int, optional (default = 20)
        Number of bins for the mean‑dispersion normalisation.
    Returns
    -------
    hvgs : np.ndarray of indices (dtype=int)
        Columns that are selected as HVGs.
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

    # top‑n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """
    Diffuse `data` with the diffusion operator `diff_op` and return the
    arithmetic mean of the states 0 … n_iter (the 0‑step is the original data).

    Parameters
    ----------
    data : np.ndarray (n_cells, n_features) – row‑stochastic matrix.
    diff_op : scipy.sparse.spmatrix (n_cells, n_cells) – row‑stochastic.
    n_iter : int – number of diffusion steps (t).

    Returns
    -------
    np.ndarray of the same shape as ``data`` – the averaged diffusion.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                     # include the original state

    for _ in range(n_iter):
        cur = diff_op.dot(cur)           # one diffusion step
        acc += cur                       # accumulate

    return acc / (n_iter + 1.0)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.
    For 0 < x < thresh the mapping  x → x²/(x+β)  is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : array‑like (non‑negative)
    beta : float – shrinkage strength.
    thresh : float, optional (default = 1.0) – upper bound for “small”.

    Returns
    -------
    np.ndarray with the same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos_mask = X > 0
    small_mask = pos_mask & (X < thresh)

    out = np.zeros_like(X, dtype=np.float64)

    # shrink only the small values
    x_small = X[small_mask]
    out[small_mask] = (x_small * x_small) / (x_small + beta)

    # keep larger values unchanged
    out[pos_mask & ~small_mask] = X[pos_mask & ~small_mask]

    return out


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each gene so that its column sum matches the original raw column sum.
    Scaling factors are clipped to ``[1/clip, clip]`` to avoid extreme amplification.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


# ---------------------------------------------------------------
#  Main denoising routine
# ---------------------------------------------------------------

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
    beta_shrink=0.05,
    shrink_thresh=0.8,
    blend_alpha=0.0,
    per_cell_rescale=True,
    scale_columns=False,
    column_scale_clip=5.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC diffusion
    pipeline that respects the “reversed normalisation” trick.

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
        Strategy for HVG selection. ``"disp"`` (default) uses the mean‑dispersion
        approach; ``"var"`` falls back to pure variance ranking.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the **raw** count
        matrix *after* the inverse transform.  The default ``0.0`` means that
        only the diffused (smoothed) version is returned.

    per_cell_rescale : bool (default True)
        After the inverse √‑transform, each cell is rescaled to its original
        library size (sum of raw counts).  This greatly improves the log‑CPM
        MSE while keeping the Poisson loss low.

    scale_columns : bool, default False
        If True, each gene is additionally rescaled to reproduce its original
        raw total (clipped by ``column_scale_clip``).  Turned off by default
        because per‑cell rescaling already preserves the most important
        count statistics.

    column_scale_clip : float, default 5.0
        Maximal absolute multiplicative factor applied during column scaling.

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

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)   # dense view
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        # 1 % of cells, but enforce a minimum of 5
        knn = max(5, int(0.01 * n_cells))
    if t is None:
        t = 3                     # three diffusion steps (average includes 0‑step)
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "hvg_method:", hvg_method)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform (Anscombe‑like)
    # ------------------------------------------------------------------
    # Adding 0.5 avoids bias at zero.
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Row‑normalise the √‑space – this creates a row‑stochastic matrix
    # ------------------------------------------------------------------
    # L_i = Σ_j sqrt(count_ij + 0.5)  (shape: (n_cells, 1))
    L_sqrt = X_sqrt.sum(axis=1, keepdims=True)            # (n_cells, 1)
    X_norm = X_sqrt / L_sqrt                               # each row sums to 1

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection (performed on the row‑stochastic matrix)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:   # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]      # data that will be used for graph construction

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
    diff_op = graph.diff_op      # row‑stochastic diffusion operator (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised √‑space.
    #    Multi‑step averaging that includes the 0‑step state.
    # ------------------------------------------------------------------
    diffused = _diffuse_average_including_self(X_norm, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Optional blending with the *raw* counts **after** the inverse
    #    transform (blend_alpha = 0 → no blending).
    # ------------------------------------------------------------------
    # (blending is performed later, after we have a count matrix).

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform (exact) → back to raw‑scale counts
    # ------------------------------------------------------------------
    # sqrt_est = diffused * L_sqrt   (broadcast over genes)
    sqrt_est = diffused * L_sqrt
    # count_est = (sqrt_est)^2 - 0.5
    counts_est = np.square(sqrt_est) - 0.5
    # Numerical safety – clip negative values to zero
    np.maximum(counts_est, 0.0, out=counts_est)

    # ------------------------------------------------------------------
    # 9️⃣  Per‑cell rescaling to original library sizes  (very powerful for MSE)
    # ------------------------------------------------------------------
    if per_cell_rescale:
        raw_cell_sum = X_arr.sum(axis=1, keepdims=True)          # (n_cells, 1)
        est_cell_sum = counts_est.sum(axis=1, keepdims=True)    # (n_cells, 1)
        # avoid division by zero (should never happen after diffusion)
        scale_factors = raw_cell_sum / (est_cell_sum + 1e-12)
        counts_est = counts_est * scale_factors

    # ------------------------------------------------------------------
    # 🔟  Optional gene‑wise column scaling (kept off by default)
    # ------------------------------------------------------------------
    if scale_columns:
        counts_est = _scale_columns_to_raw(
            counts_est, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 🔢  Conditional shrinkage of sub‑1 values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        counts_est = _shrink_small_values_conditional(
            counts_est, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🔄  Optional blending with the *raw* count matrix.
    # ------------------------------------------------------------------
    if blend_alpha > 0.0:
        counts_est = blend_alpha * counts_est + (1.0 - blend_alpha) * X_arr

    # ------------------------------------------------------------------
    # 🧹  Final safety – enforce non‑negativity (again) and make dense
    # ------------------------------------------------------------------
    np.maximum(counts_est, 0.0, out=counts_est)

    return counts_est
