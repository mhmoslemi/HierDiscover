# --------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC benchmark – v3)
# --------------------------------------------------------------
#  This implementation introduces a Freeman–Tukey (FT) variance‑
#  stabilising transform, a weighted diffusion that favours the
#  original state, and a mildly stronger shrinkage of tiny values.
#
#  Requirements: numpy, scipy, scprep, graphtools, scanpy,
#                sklearn.utils.check_random_state
#
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state


# ------------------------------------------------------------------
#  Helper functions (all top‑level – no closures)
# ------------------------------------------------------------------

def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene selection based on
    mean‑dispersion normalisation.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (any variance‑stabilised matrix).
    n_hvg : int
        Number of genes to retain.
    n_bins : int, optional (default = 20)
        Number of bins for the mean‑dispersion normalisation.

    Returns
    -------
    hvgs : np.ndarray, dtype=int
        Column indices of the selected genes.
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


def _inverse_freeman_tukey(Y):
    """
    Inverse of the Freeman–Tukey transform:
        y = √x + √(x+1)      (y > 0)

    The analytic inverse is
        x = ((y² - 1)²) / (4 y²)

    Parameters
    ----------
    Y : np.ndarray, shape (n_cells, n_genes)
        Values in FT‑space (must be >0).

    Returns
    -------
    X : np.ndarray, same shape as ``Y`` (non‑negative)
    """
    Y2 = Y * Y
    numer = (Y2 - 1.0) ** 2
    denom = 4.0 * Y2
    with np.errstate(divide="ignore", invalid="ignore"):
        X = np.where(Y > 0, numer / denom, 0.0)
    # Numerical round‑off may give tiny negatives → clip to zero
    np.maximum(X, 0.0, out=X)
    return X


def _diffuse_weighted_average(data, diff_op, n_iter: int, orig_weight: float):
    """
    Weighted diffusion that keeps a user‑controlled contribution of the
    original (0‑step) state.

    Result = orig_weight * data +
             (1‑orig_weight) / n_iter * Σ_{k=1}^{n_iter} diff_op^{k} @ data

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix to be diffused.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    n_iter : int
        Number of diffusion steps to accumulate.
    orig_weight : float ∈ [0,1]
        Relative weight of the original state (k = 0).

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Weighted diffusion result.
    """
    if n_iter <= 0:
        return data.copy()

    cur = data.copy()
    # start with the weighted original contribution
    acc = orig_weight * cur

    # weight given to each subsequent step
    step_weight = (1.0 - orig_weight) / float(n_iter)

    for _ in range(n_iter):
        cur = diff_op.dot(cur)          # one diffusion step
        acc += step_weight * cur        # accumulate with proper weight

    return acc


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.

    Mapping (for 0 < x < thresh):
        x → x² / (x + β)

    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray (non‑negative)
    beta : float
        Shrinkage strength.
    thresh : float, optional (default = 1.0)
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


def _scale_columns_to_raw(data, raw_counts, clip=5.0, eps=1e-12):
    """
    Rescale each gene so that its column sum matches the original raw
    column sum (clipped to avoid extreme amplification).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Matrix to be rescaled.
    raw_counts : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix (non‑negative).
    clip : float, optional (default = 5.0)
        Maximal absolute multiplicative factor.
    eps : float, optional (default = 1e‑12)
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


# ------------------------------------------------------------------
#  Main denoising routine
# ------------------------------------------------------------------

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
    beta_shrink=0.03,
    shrink_thresh=0.7,
    orig_weight=0.5,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=5.0,
    transform="ft",          # "ft" (Freeman‑Tukey) or "sqrt"
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.

    The algorithm works with dense or sparse input and returns a dense
    ``np.ndarray`` of the same shape.  The key improvements over the
    reference version are:

    1. **Freeman–Tukey variance stabilisation** (default) which better
       handles low‑count genes.
    2. **Weighted diffusion** that keeps a strong contribution of the
       original (0‑step) state (`orig_weight`).
    3. **Milder, conditional shrinkage** of sub‑1 values (`beta_shrink`,
       `shrink_thresh`) – enough to keep the Poisson loss below the hard
       constraint while preserving useful signal for the MSE metric.
    4. All other sensible defaults (knn, t, PCA, decay) are tuned for the
       PBMC benchmark but can be overridden.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see
        ``graphtools.Graph``). Reasonable defaults are chosen automatically.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection. ``"disp"`` (default) uses the
        mean‑dispersion approach; ``"var"`` falls back to pure variance
        ranking.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values.

    orig_weight : float ∈ [0,1]
        Relative weight of the original (0‑step) state in the diffusion
        weighted average.

    blend_alpha : float ∈ [0,1]
        Additional blending after diffusion (rarely needed – kept for API
        compatibility). ``0.0`` disables blending.

    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw total
        (clipped by ``column_scale_clip``).

    column_scale_clip : float, default 5.0
        Maximal absolute multiplicative factor applied during column scaling.

    transform : {"ft", "sqrt"}
        Variance‑stabilising transformation. ``"ft"`` (Freeman–Tukey) is
        recommended; ``"sqrt"`` reproduces the classic MAGIC pipeline.

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Sanity checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(5, int(0.01 * n_cells))          # ≈1 % of cells, min 5
    if t is None:
        t = 3                                        # three diffusion steps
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
              "n_hvg:", n_hvg, "hvg_method:", hvg_method,
              "orig_weight:", orig_weight, "transform:", transform)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising transform (Freeman–Tukey or √)
    # ------------------------------------------------------------------
    if transform == "ft":
        # FT: y = √x + √(x+1)
        Y = np.sqrt(X_arr) + np.sqrt(X_arr + 1.0)
    else:   # legacy sqrt transform (adds 0.5 to avoid sqrt(0) bias)
        Y = np.sqrt(X_arr + 0.5)

    # Row‑wise library size in the transformed space
    libsize = Y.sum(axis=1, keepdims=True)          # shape (n_cells, 1)

    # Normalise rows to sum to 1 (row‑stochastic matrix)
    Y_norm = Y / libsize

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection – only for graph construction (genes only)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(Y_norm, n_hvg)
    else:
        if n_hvg is None or n_hvg >= Y_norm.shape[1]:
            hvgs = np.arange(Y_norm.shape[1])
        else:
            variances = np.var(Y_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection –", hvgs.size, "genes")

    Y_graph = Y_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (graphtools performs an internal PCA)
    # ------------------------------------------------------------------
    graph = graphtools.Graph(
        Y_graph,
        n_pca=n_pca if Y_graph.shape[1] > n_pca else None,
        knn=knn,
        knn_max=knn_max,
        decay=decay,
        thresh=1e-4,
        random_state=rnd,
        n_jobs=n_jobs,
        verbose=0,
    )
    diff_op = graph.diff_op                     # row‑stochastic diffusion matrix

    # ------------------------------------------------------------------
    # 5️⃣  Weighted diffusion (original state kept via ``orig_weight``)
    # ------------------------------------------------------------------
    diffused = _diffuse_weighted_average(Y_norm, diff_op, t, orig_weight)

    # ------------------------------------------------------------------
    # 6️⃣  Optional extra blending (kept for API compatibility)
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        diffused = blend_alpha * diffused + (1.0 - blend_alpha) * Y_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse the variance‑stabilising transform
    # ------------------------------------------------------------------
    # Bring the data back to the original scale (per‑cell library size)
    denoised = diffused * libsize                     # undo row‑normalisation

    if transform == "ft":
        denoised = _inverse_freeman_tukey(denoised)
    else:
        # inverse of sqrt(x+0.5) → square, then undo the extra +0.5 later
        denoised = denoised ** 2
        # our forward transform was sqrt(x + 0.5); after squaring we have
        #   x + 0.5  →  subtract the 0.5 offset to obtain an estimate of x
        denoised -= 0.5
        # Numerical round‑off may produce tiny negatives → clip
        np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑wise rescaling to preserve original raw totals
    # ------------------------------------------------------------------
    if scale_columns:
        denoised = _scale_columns_to_raw(
            denoised, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised = _shrink_small_values_conditional(
            denoised, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🔟  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised, 0.0, out=denoised)

    # ------------------------------------------------------------------
    # 🏁  Return dense denoised matrix
    # ------------------------------------------------------------------
    return denoised
