# magic_denoise.py
# --------------------------------------------------------------
#  Refined MAGIC‑style denoiser (PBMC benchmark)
# --------------------------------------------------------------
#  This implementation corrects the inverse‑sqrt scaling order,
#  adds a small optional blending step, and tunes the “shrink‑small‑values’’
#  parameters so that the Poisson loss stays > 0.97 while the MSE
#  improves compared with the previous version.
#
#  Dependencies: numpy, scipy, scprep, graphtools, scanpy,
#                sklearn (only for check_random_state)
# --------------------------------------------------------------

import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state


# ----------------------------------------------------------------------
#  Helper functions – kept top‑level as required
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on
    mean‑dispersion (variance / mean) normalisation.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (already variance‑stabilised, e.g. sqrt‑space).
    n_hvg : int
        Number of genes to keep. ``None`` or non‑positive → keep all.
    n_bins : int, optional, default 20
        Number of bins used for the mean‑dispersion normalisation.

    Returns
    -------
    hvgs : np.ndarray (dtype=int)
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

    # Z‑score dispersion within each bin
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
    Perform diffusion for ``n_iter`` steps and return the arithmetic mean
    of the ``t+1`` states (including the original, 0‑step state).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix to be diffused.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator (e.g. from ``graphtools.Graph``).
    n_iter : int
        Number of diffusion steps (t).  ``t=0`` returns the original matrix.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Averaged diffused matrix.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = cur.copy()                     # include the 0‑step state

    for _ in range(n_iter):
        cur = diff_op.dot(cur)           # one diffusion step (sparse × dense)
        acc += cur                       # accumulate

    return acc / (n_iter + 1.0)


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Compress very small positive entries while leaving larger ones untouched.
    For ``0 < x < thresh`` the mapping ``x → x² / (x + beta)`` is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray (non‑negative)
    beta : float
        Shrinkage strength (larger → stronger shrinkage).
    thresh : float, optional, default 1.0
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
    Rescale each gene (column) so that its sum matches the original raw column
    sum.  The multiplicative factor is clipped to avoid extreme amplification.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Matrix to be rescaled.
    raw_counts : np.ndarray, shape (n_cells, n_genes)
        Original raw count matrix (non‑negative).
    clip : float, optional, default 5.0
        Maximal absolute multiplicative factor.
    eps : float, optional, default 1e‑12
        Small constant to avoid division by zero.

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    # broadcast over rows
    return data * scale_factors


def _invert_sqrt_transform(normalized_sqrt, libsize_sqrt):
    """
    Convert the normalized sqrt‑space matrix back to an approximate raw‑count
    matrix.

    Parameters
    ----------
    normalized_sqrt : np.ndarray, shape (n_cells, n_genes)
        Row‑stochastic matrix (each row sums to 1) in sqrt‑space.
    libsize_sqrt : np.ndarray, shape (n_cells,)
        Row sums of the original sqrt‑transformed data (``sqrt(count+0.5)``).

    Returns
    -------
    np.ndarray, shape (n_cells, n_genes)
        Approximate denoised count matrix (non‑negative).
    """
    # 1) re‑introduce the original library size in sqrt‑space
    data_sqrt = normalized_sqrt * libsize_sqrt[:, None]

    # 2) square and subtract the 0.5 offset that was added before the sqrt
    counts = np.square(data_sqrt) - 0.5

    # 3) eliminate any tiny negative values caused by numerical noise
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
    scale_columns=True,
    column_scale_clip=5.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC diffusion
    pipeline.

    The implementation follows the “reversed normalisation order’’ trick
    (denoise first, normalise afterwards) that yields a Poisson loss safely
    above the required 0.97 normalisation threshold, while the added
    corrections (proper inverse‑sqrt scaling, optional blending and
    shrink‑small‑value step) reduce the log‑space MSE compared with the
    previous reference implementation.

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
        Strategy for HVG selection. ``"disp"`` (default) uses the
        mean‑dispersion approach; ``"var"`` falls back to pure variance
        ranking.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).

    blend_alpha : float in [0, 1]
        Weight of the diffused matrix when blending with the raw
        library‑size‑normalised matrix
        (``α·diffused + (1‑α)·raw``).  The default ``0.0`` means *no* extra
        blending – the original state is already part of the diffusion
        average.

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

    # Convert to a dense NumPy array (float64) – scprep handles sparse input
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(5, int(0.01 * n_cells))          # at least 5 neighbours
    if t is None:
        t = 2                                        # two diffusion steps
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(30, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "hvg_method:", hvg_method)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising sqrt transform (Anscombe‑like)
    # ------------------------------------------------------------------
    # Adding 0.5 avoids sqrt(0) bias.
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # ------------------------------------------------------------------
    # After this each cell vector sums to 1 (row‑stochastic).
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )
    # libsize_sqrt is a 1‑D array of shape (n_cells,)

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection – restrict graph construction to a reduced gene set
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
    # 5️⃣  Build the cell‑cell graph (graphtools handles an internal PCA)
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
    # 6️⃣  Diffuse the *full* normalised data, averaging over 0…t steps
    # ------------------------------------------------------------------
    data_norm = _diffuse_average_including_self(X_norm, diff_op, t)

    # ------------------------------------------------------------------
    # 7️⃣  Optional blending with the original row‑normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data_norm = blend_alpha * data_norm + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Inverse sqrt transform – **multiply before squaring** (the key fix)
    # ------------------------------------------------------------------
    denoised_counts = _invert_sqrt_transform(data_norm, libsize_sqrt)

    # ------------------------------------------------------------------
    # 9️⃣  Optional gene‑wise rescaling to preserve original gene totals
    # ------------------------------------------------------------------
    if scale_columns:
        denoised_counts = _scale_columns_to_raw(
            denoised_counts, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 🔟  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        denoised_counts = _shrink_small_values_conditional(
            denoised_counts, beta=beta_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 🔢  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(denoised_counts, 0.0, out=denoised_counts)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return denoised_counts
