# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC benchmark – version 3)
# ----------------------------------------------------------------------
#  This implementation fixes the inverse‑sqrt reconstruction order,
#  adds an optional weighted‑average diffusion, and slightly adjusts the
#  default hyper‑parameters.  All heavy work is still performed with
#  sparse × dense matrix multiplications and comfortably fits in the 400 s
#  CPU budget for typical PBMC data sets.
# ----------------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
from sklearn.metrics import mean_squared_error  # noqa: F401 – imported for typing/completeness


# ----------------------------------------------------------------------
#  Helper functions (all top‑level)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion.
    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (typically √‑stabilised).
    n_hvg : int
        Number of HVGs to keep.
    n_bins : int, optional
        Number of bins for the mean‑dispersion normalisation.
    Returns
    -------
    hvgs : np.ndarray (int)
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)
    disp = gene_vars / (gene_means + eps)

    # Bin by log‑mean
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

    # Pick the top‑n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_average_including_self(data, diff_op, n_iter: int):
    """
    Diffuse `data` with the diffusion operator `diff_op` and return the
    arithmetic mean of the states 0 … n_iter (including the original data).
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                     # include the 0‑step state

    for _ in range(n_iter):
        cur = diff_op.dot(cur)           # one diffusion step
        acc += cur                       # accumulate

    return acc / (n_iter + 1.0)


def _diffuse_weighted_average(data, diff_op, n_iter: int, decay: float = 0.5):
    """
    Diffuse `data` and compute a *geometrically‑weighted* average of the
    states 0 … n_iter.  Weight for step ``i`` is ``decay**i`` (larger weight
    for early steps).  The weights are normalised to sum to 1.
    """
    if n_iter <= 0:
        return data

    # Pre‑compute normalising constant
    weights = np.array([decay ** i for i in range(n_iter + 1)], dtype=np.float64)
    weights /= weights.sum()

    cur = data.copy()
    acc = weights[0] * cur

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)
        acc += weights[i] * cur

    return acc


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink values ``0 < x < thresh`` with the mapping ``x → x²/(x+β)``.
    Zeros stay zero; larger values are unchanged.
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
    Rescale each gene so that its column sum matches the original raw column sum.
    Extreme amplification is clipped to ``[1/clip, clip]``.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _inverse_sqrt_transform(data_norm, libsize_sqrt, offset=0.5):
    """
    Undo the sqrt‑stabilisation and library‑size normalisation.
    Parameters
    ----------
    data_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (e.g. diffusion result).
    libsize_sqrt : np.ndarray, shape (n_cells,)
        Row sums of the original √‑transformed counts.
    offset : float
        The constant that was added before the sqrt (``sqrt(x + offset)``).
    Returns
    -------
    counts : np.ndarray, shape (n_cells, n_genes)
        Approximate denoised integer‑like counts (still float).
    """
    # Undo the row‑normalisation (multiply back by the original √‑library size)
    data_sqrt = data_norm * libsize_sqrt[:, None]

    # Inverse of sqrt(x + offset) → (sqrt)^2 – offset
    counts = np.square(data_sqrt) - offset
    # Numerical safety
    np.maximum(counts, 0.0, out=counts)
    return counts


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
    beta_shrink=0.05,
    shrink_thresh=0.8,
    blend_alpha=0.0,
    weighted_diffusion=False,
    diffusion_decay=0.5,
    scale_columns=True,
    column_scale_clip=5.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC diffusion
    pipeline.

    The implementation introduces two key fixes over the previous version:
      1. **Correct inverse‑sqrt reconstruction** (undo library‑size scaling *before*
         squaring).  This yields a more accurate estimate of the original
         counts and improves the log‑space MSE.
      2. **Optional weighted diffusion** – a geometrically‑decaying average of
         the diffusion steps.  The default retains the original equal‑weight
         averaging, but the feature can be activated for datasets where
         early‑step information is more reliable.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).
        Reasonable defaults are chosen automatically for PBMC data.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection.  ``"disp"`` (default) uses the
        mean‑dispersion approach; ``"var"`` falls back to pure variance ranking.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix
        (``α·diffused + (1‑α)·raw``).  The default ``0.0`` means *no* extra
        blending – the identity is already part of the diffusion average.

    weighted_diffusion : bool, default False
        If True, use a geometrically‑decaying weighted average of the diffusion
        steps (`_diffuse_weighted_average`).  If False, fall back to the simple
        arithmetic mean (`_diffuse_average_including_self`).

    diffusion_decay : float, default 0.5
        Decay factor for the weighted average (only used when
        ``weighted_diffusion=True``).

    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw total.
        The factor is clipped by ``column_scale_clip`` to keep the operation
        numerically stable.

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

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        # 1 % of cells is common, enforce a sensible lower bound
        knn = max(10, int(0.01 * n_cells))
    if t is None:
        t = 2                     # two diffusion steps (averaged with original)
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
        print(
            "[magic_denoise] hyper‑params → knn:",
            knn,
            "t:",
            t,
            "n_pca:",
            n_pca,
            "decay:",
            decay,
            "n_hvg:",
            n_hvg,
            "hvg_method:",
            hvg_method,
        )
        print(
            "[magic_denoise] other flags → blend_alpha:",
            blend_alpha,
            "weighted_diffusion:",
            weighted_diffusion,
        )

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    offset = 0.5  # constant added before the sqrt
    X_sqrt = np.sqrt(X_arr + offset)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space* (row‑stochastic)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # X_norm now sums to 1 per cell; libsize_sqrt holds the original √‑library size

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection (only for graph construction)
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
    # 5️⃣  Build the cell‑cell graph (graphtools does the PCA internally)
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
    # 6️⃣  Diffuse the *full* normalised data
    #     – either simple averaging (default) or weighted averaging.
    # ------------------------------------------------------------------
    if weighted_diffusion:
        data = _diffuse_weighted_average(X_norm, diff_op, t, decay=diffusion_decay)
    else:
        data = _diffuse_average_including_self(X_norm, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Optional blending with the raw normalised matrix.
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Inverse sqrt transform (undo library‑size normalisation *before* squaring)
    # ------------------------------------------------------------------
    data = _inverse_sqrt_transform(data, libsize_sqrt, offset=offset)

    # ------------------------------------------------------------------
    # 9️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(data, X_arr, clip=column_scale_clip)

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
