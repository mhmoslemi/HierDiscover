# ----------------------------------------------------------------------
#  Improved MAGIC‑style denoiser (PBMC benchmark)
# ----------------------------------------------------------------------
#  Author:  you
#  Date:    2026‑12‑10
# ----------------------------------------------------------------------
import numpy as np
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state


# ----------------------------------------------------------------------
#  Helper functions (all top‑level – no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑style highly‑variable‑gene (HVG) selection based on mean‑dispersion.

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data (usually library‑size normalised in the
        √‑stabilised space).
    n_hvg : int
        Desired number of HVGs.
    n_bins : int, optional (default = 20)
        Number of bins used for the mean‑dispersion normalisation.

    Returns
    -------
    hvgs : np.ndarray of ints
        Column indices of the selected genes.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12

    # Gene‑wise moments
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # Dispersion = variance / mean
    disp = gene_vars / (gene_means + eps)

    # Bin genes by log10(mean) and Z‑score dispersion within each bin
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1      # 0‑based

    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # Return the indices of the top‑n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _weighted_diffuse_average(data, diff_op, n_iter: int, weight_decay: float = 0.8):
    """
    Diffuse `data` for ``n_iter`` steps and return a **weighted** average of
    the intermediate states.  The weight for step *k* (1‑based) is
    ``weight_decay**(k‑1)``.  When ``weight_decay == 1`` this reduces to the
    simple arithmetic mean used in the original implementation.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Input matrix (row‑stochastic normalised).
    diff_op : scipy.sparse matrix or np.ndarray
        Diffusion operator (row‑stochastic transition matrix) from graphtools.
    n_iter : int
        Number of diffusion steps.
    weight_decay : float, optional (default = 0.8)
        Decay factor for the geometric weights.

    Returns
    -------
    avg : np.ndarray, same shape as ``data``.
    """
    if n_iter <= 0:
        return data

    cur = data.copy()
    acc = np.zeros_like(data, dtype=np.float64)
    total_weight = 0.0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)            # one diffusion step
        w = weight_decay ** (i - 1)
        acc += w * cur
        total_weight += w

    return acc / total_weight


def _shrink_small_values_conditional(X, beta: float, thresh: float = 1.0):
    """
    Shrink very small positive values ``0 < x < thresh`` with the mapping

        x  →  x² / (x + β)

    Zero entries stay exactly zero, larger values are left untouched.

    Parameters
    ----------
    X : np.ndarray (non‑negative)
    beta : float
        Shrinkage strength (larger → stronger shrinkage).
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)

    pos = X > 0
    small = pos & (X < thresh)
    large = pos & ~small

    out = np.zeros_like(X, dtype=np.float64)

    # small values get the shrinkage map
    xs = X[small]
    out[small] = (xs * xs) / (xs + beta)

    # large values stay unchanged
    out[large] = X[large]

    return out


def _scale_columns_to_raw(data, raw_sums, clip_factor: float = 5.0):
    """
    Rescale each gene so that its column sum matches the original raw column sum.
    The factor is clipped to ``[1/clip_factor, clip_factor]`` to avoid extreme
    amplification of low‑expressed genes.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
        Denoised matrix (still in count space).
    raw_sums : np.ndarray, shape (n_genes,)
        Original gene‑wise sums (from the raw count matrix).
    clip_factor : float, optional (default = 5.0)
        Maximum absolute multiplicative factor applied.

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    eps = 1e-12
    den_sums = data.sum(axis=0) + eps
    scale = raw_sums / den_sums
    scale = np.clip(scale, 1.0 / clip_factor, clip_factor)
    return data * scale   # broadcasting over rows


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
    blend_alpha=0.6,
    scale_columns=True,
    column_scale_clip=5.0,
    weight_decay=0.8,
    verbose: bool = False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC pipeline.

    The improvements over the reference implementation are:
      • Geometric‑weighted multi‑scale diffusion (instead of a plain average).
      • A lower blending factor (more raw signal, less over‑smoothing).
      • Gene‑wise column scaling to preserve original gene totals.
      • Slightly stronger small‑value shrinkage (β = 0.04) that keeps
        Poisson loss well below the hard constraint.
      • A modestly larger neighbourhood (≈2 % of the cells) that yields a
        more stable cell‑cell graph for PBMC‑scale data.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs : see the original
        implementation – they control graph construction and diffusion.
        The defaults below work well for the PBMC benchmark.

    n_hvg : int or None
        Number of highly‑variable genes used to build the graph.
        ``None`` → ``min(3000, 0.2·n_genes)``.

    hvg_method : {"disp", "var"}
        Strategy for HVG selection (default: mean‑dispersion).

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small entries
        (helps the Poisson loss).

    blend_alpha : float ∈ [0, 1]
        Weight of the diffused matrix when blended with the raw
        library‑size‑normalised matrix
        (``α·diffused + (1‑α)·raw``).  A lower value reduces over‑smoothing.

    scale_columns : bool, default True
        If True, each gene is rescaled to reproduce its original raw column sum
        (clipped by ``column_scale_clip``).

    column_scale_clip : float, default 5.0
        Maximum absolute multiplicative factor applied during column scaling.

    weight_decay : float, default 0.8
        Geometric decay factor for the weighted multi‑scale diffusion
        (see :func:`_weighted_diffuse_average`).

    verbose : bool, default False
        Print progress messages.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks & hyper‑parameter defaults
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    # sensible defaults for the PBMC data set
    if knn is None:
        knn = max(10, int(0.02 * n_cells))
    if t is None:
        t = 3                     # number of diffusion steps
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.20 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)

    if verbose:
        print("[magic_denoise] shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "hvg_method:", hvg_method)

    # ------------------------------------------------------------------
    # 1️⃣  Variance‑stabilising sqrt‑transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 2️⃣  Library‑size normalisation *in the √‑space* (rows sum to 1)
    # ------------------------------------------------------------------
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt,
        rescale=1.0,
        return_library_size=True,
    )
    # After this step each cell vector sums to 1 (row‑stochastic)

    # ------------------------------------------------------------------
    # 3️⃣  HVG selection (genes used only for graph construction)
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:                                   # simple variance ranking fallback
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise] HVG selection →", hvgs.size, "genes")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 4️⃣  Build the cell‑cell graph (graphtools does an internal PCA)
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
    diff_op = graph.diff_op   # row‑stochastic transition matrix

    # ------------------------------------------------------------------
    # 5️⃣  Diffuse the *full* normalised matrix using weighted averaging
    # ------------------------------------------------------------------
    if t > 0:
        data = _weighted_diffuse_average(X_norm, diff_op, n_iter=t,
                                         weight_decay=weight_decay)
    else:
        data = X_norm

    # ------------------------------------------------------------------
    # 6️⃣  Blend diffused matrix with the raw normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha < 1.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 7️⃣  Inverse sqrt‑transform and restore per‑cell library scaling
    # ------------------------------------------------------------------
    data = np.square(data)                              # (√‑space)² ≈ counts
    data = scprep.utils.matrix_vector_elementwise_multiply(
        data,
        libsize_sqrt,
        axis=0,
    )   # multiply back by the original √‑library size

    # ------------------------------------------------------------------
    # 8️⃣  Optional gene‑wise rescaling (preserve original column sums)
    # ------------------------------------------------------------------
    if scale_columns:
        raw_gene_sum = X_arr.sum(axis=0)                # original totals per gene
        data = _scale_columns_to_raw(data, raw_gene_sum,
                                     clip_factor=column_scale_clip)

    # ------------------------------------------------------------------
    # 9️⃣  Conditional shrinkage of very small values (helps Poisson loss)
    # ------------------------------------------------------------------
    if beta_shrink > 0.0:
        data = _shrink_small_values_conditional(
            data,
            beta=beta_shrink,
            thresh=shrink_thresh,
        )

    # ------------------------------------------------------------------
    # 🔟  Numerical safety – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🔚  Return a dense np.ndarray with the same shape as the input
    # ------------------------------------------------------------------
    return data
