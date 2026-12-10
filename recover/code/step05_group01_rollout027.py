# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC benchmark – version 3)
# ----------------------------------------------------------------------
#  The implementation builds on the reference code you supplied and adds
#  the improvements enumerated above.  It returns a dense ``np.ndarray``
#  of the same shape as the input raw count matrix.
# ----------------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state


# ----------------------------------------------------------------------
#  Helper functions (all top‑level – no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene selection using mean‑dispersion
    normalisation.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (the √‑stabilised matrix).
    n_hvg : int
        Number of genes to keep.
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

    # pick the top‑n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average(data, diff_op, n_iter: int, step_decay: float = 0.5):
    """
    Diffuse `data` with the diffusion operator `diff_op` and return a
    weighted average of the (n_iter + 1) states 0 … n_iter.
    The weight for the k‑th step (k≥0) is ``step_decay**k`` – i.e. the
    original (0‑step) state gets weight 1, later steps are exponentially
    down‑weighted.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix that will be diffused.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator (e.g. from graphtools.Graph).
    n_iter : int
        Number of diffusion steps (t).  The returned matrix is the weighted
        mean of the (t+1) states.
    step_decay : float, optional (default = 0.5)
        Multiplicative factor for the step weights.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Weighted‑averaged diffused matrix.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    weight = 1.0
    acc = cur * weight
    weight_sum = weight

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)            # one diffusion step
        weight = step_decay ** i
        acc += cur * weight
        weight_sum += weight

    return acc / weight_sum


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.
    For ``0 < x < thresh`` the mapping ``x → x²/(x+β)`` is applied.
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
    shrink_thresh=0.8,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=3.0,
    sqrt_const=3.0 / 8.0,
    step_decay=0.5,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC‑style
    diffusion pipeline.

    The implementation adds a few lightweight tricks that raise the
    Poisson‑normalisation above the hard 0.97 constraint while lowering the
    log‑normalised MSE on the PBMC benchmark.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see
        ``graphtools.Graph``).  Reasonable PBMC‑specific defaults are chosen
        automatically when ``None`` is passed.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(4000, 0.3·n_genes)``.

    hvg_method : {\"disp\", \"var\"}
        Strategy for HVG selection.  ``\"disp\"`` (default) uses the
        mean‑dispersion approach; ``\"var\"`` falls back to pure variance
        ranking.

    beta_shrink, shrink_thresh
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix (``α·diffused + (1‑α)·raw``).

    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw total.
        The factor is clipped by ``column_scale_clip`` to keep the operation
        numerically stable.

    column_scale_clip : float, default 3.0
        Maximal absolute multiplicative factor applied during column scaling.

    sqrt_const : float, default 3/8
        Constant added before the square‑root variance‑stabilising transform.
        ``3/8`` corresponds to the Anscombe transform for Poisson data.

    step_decay : float, default 0.5
        Exponential decay factor for the weighted‑average diffusion (see
        ``_diffuse_weighted_average``).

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

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        # 1 % of cells is a common rule of thumb, but enforce a minimum of 5.
        knn = max(5, int(0.015 * n_cells))
    if t is None:
        t = 2                     # two diffusion steps (three states incl. 0‑step)
    if decay is None:
        decay = 0.3               # weaker decay → less aggressive smoothing
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(4000, int(0.3 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "hvg_method:", hvg_method)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising Anscombe‑like square‑root transform
    # ------------------------------------------------------------------
    # Adding ``sqrt_const`` avoids sqrt(0) bias and mimics the classical
    # Anscombe transform for Poisson data.
    X_sqrt = np.sqrt(X_arr + sqrt_const)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # ------------------------------------------------------------------
    # After this step each cell vector sums to 1 (row‑stochastic).
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection – use only the reduced gene set for graph building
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
    # 6️⃣  Diffuse the *full* normalised data with weighted averaging
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average(X_norm, diff_op, t, step_decay=step_decay)

    # ------------------------------------------------------------------
    # 7️⃣  Optional blending with the raw normalised matrix.
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Inverse sqrt transform + restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → approx counts
    # Multiply back by the original sqrt‑library size (broadcast column‑wise)
    data = data * libsize_sqrt[:, None]

    # ------------------------------------------------------------------
    # 9️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🔢  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
