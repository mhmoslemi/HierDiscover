import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state
import anndata
import sklearn.metrics


# ----------------------------------------------------------------------
#  Helper functions (all top‑level, no closures)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like highly‑variable‑gene (HVG) selection based on mean‑dispersion
    normalisation.  Operates on a (cell × gene) matrix that is *already*
    library‑size normalised (row‑stochastic) and variance‑stabilised (sqrt).

    Parameters
    ----------
    X_norm : np.ndarray, shape (n_cells, n_genes)
        Row‑normalised data.
    n_hvg : int
        Desired number of highly variable genes.
    n_bins : int, optional (default = 20)
        Number of bins for the mean‑dispersion normalisation.

    Returns
    -------
    hvgs : np.ndarray of ``int``
        Column indices of the selected HVGs.
    """
    if n_hvg is None or n_hvg <= 0 or n_hvg >= X_norm.shape[1]:
        return np.arange(X_norm.shape[1])

    eps = 1e-12

    # genewise statistics
    gene_means = np.mean(X_norm, axis=0)
    gene_vars = np.var(X_norm, axis=0)

    # raw dispersion (variance / mean)
    disp = gene_vars / (gene_means + eps)

    # bin genes by log10(mean)
    log_means = np.log10(gene_means + eps)
    bin_edges = np.linspace(log_means.min(), log_means.max(), n_bins + 1)
    bin_idx = np.digitize(log_means, bin_edges) - 1          # 0‑based

    # Z‑score the dispersion within each bin
    norm_disp = np.zeros_like(disp)
    for i in range(n_bins):
        mask = bin_idx == i
        if not np.any(mask):
            continue
        cur = disp[mask]
        cur_z = (cur - cur.mean()) / (cur.std() + eps)
        norm_disp[mask] = cur_z

    # keep the top‑n_hvg genes
    hvgs = np.argpartition(-norm_disp, n_hvg - 1)[:n_hvg]
    return hvgs


def _diffuse_weighted_average(data, diff_op, n_iter: int, weight_decay: float = 0.0):
    """
    Diffuse ``data`` with the diffusion operator ``diff_op`` and return a
    *weighted* average of the states 0 … n_iter.

    The weight for the i‑th state (i = 0 is the original matrix) is
    ``exp(-weight_decay * i)``.  When ``weight_decay == 0`` this reduces to an
    arithmetic mean (the behaviour of the original code).

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix that will be diffused.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator (e.g. from ``graphtools.Graph``).
    n_iter : int
        Number of diffusion steps to perform (t).
    weight_decay : float, optional (default = 0.0)
        Decay rate for the geometric weighting.  Larger values give more
        emphasis to the original (0‑step) state.

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Weighted‑average diffused matrix.
    """
    if n_iter <= 0:
        # No diffusion requested – simply return the input.
        return data

    # compute geometric weights for steps 0..n_iter
    steps = np.arange(n_iter + 1, dtype=np.float64)
    weights = np.exp(-weight_decay * steps)
    weight_sum = weights.sum()

    cur = data.copy()
    acc = cur * weights[0]                     # contribution of step 0

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)                # one diffusion step
        acc += cur * weights[i]

    return acc / weight_sum


def _shrink_small_values_conditional(X, beta, thresh=1.0):
    """
    Shrink very small positive entries while leaving larger ones untouched.
    For 0 < x < thresh the mapping ``x → x²/(x+β)`` is applied; zeros stay zero.

    Parameters
    ----------
    X : np.ndarray (non‑negative)
    beta : float
        Shrinkage strength (smaller → milder shrinkage).
    thresh : float, optional (default = 1.0)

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
    beta_shrink=0.02,
    shrink_thresh=0.8,
    diff_weight_decay=0.4,
    blend_alpha=0.0,
    scale_columns=True,
    column_scale_clip=5.0,
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using an enhanced MAGIC diffusion
    pipeline.

    The function keeps the overall structure of the reference implementation
    but adds a **decay‑weighted diffusion average**, a slightly more aggressive
    neighbourhood size, and a milder small‑value shrinkage.  All steps are
    performed on CPU‑only NumPy / SciPy data structures and fit comfortably
    into the 400 s runtime budget for typical PBMC data (a few thousand
    cells × a few thousand genes).

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see ``graphtools.Graph``).

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(3000, 0.2·n_genes)`` (default).

    hvg_method : {"disp", "var"}
        HVG selection strategy.  ``"disp"`` uses the mean‑dispersion
        approach defined in :func:`_select_hvg_dispersion`.  ``"var"``
        falls back to pure variance ranking.

    beta_shrink, shrink_thresh : float
        Parameters for the conditional shrinkage of very small values
        (helps the Poisson loss).  The defaults are slightly milder than the
        reference implementation.

    diff_weight_decay : float, optional (default = 0.4)
        Exponential decay rate used in the weighted diffusion average.
        ``0`` → equal weighting (original behaviour).  Larger values give
        more weight to the original (0‑step) state, reducing over‑smoothing.

    blend_alpha : float ∈ [0, 1]
        Optional blending between the diffused matrix and the raw
        library‑size‑normalised matrix:
        ``α·diffused + (1‑α)·raw``.  The default ``0.0`` means *no* extra
        blending – the original state is already part of the weighted
        average.

    scale_columns : bool, default True
        Rescale each gene after diffusion so that its column sum matches the
        original raw total (clipped by ``column_scale_clip``).  This helps
        reconstruction of very highly expressed genes.

    column_scale_clip : float, default 5.0
        Maximal absolute multiplicative factor applied during column scaling.

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic sanity checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    # Convert to a (dense) NumPy array of type float64 – all subsequent ops
    # work on dense data, which is fast for the few thousand‑cell PBMC case.
    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for PBMC)
    # ------------------------------------------------------------------
    if knn is None:
        # A modest neighbourhood that works well for most PBMC data sets.
        knn = max(10, int(0.015 * n_cells))
        knn = min(knn, 30)                 # never exceed 30 neighbours
    if t is None:
        t = 3                               # three diffusion steps → four states
    if decay is None:
        decay = 0.5
    if knn_max is None:
        knn_max = knn * 3
    if n_hvg is None:
        n_hvg = min(3000, int(0.2 * n_genes))
    if n_pca is None:
        n_pca = min(50, n_hvg)            # a slightly richer low‑dim. embedding

    if verbose:
        print("[magic_denoise]  data shape:", X_arr.shape)
        print("[magic_denoise]  hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "n_hvg:", n_hvg, "hvg_method:", hvg_method,
              "diff_weight_decay:", diff_weight_decay)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising square‑root transform
    # ------------------------------------------------------------------
    # Adding 0.5 gives an Anscombe‑style bias correction.
    X_sqrt = np.sqrt(X_arr + 0.5)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the sqrt‑space*
    # ------------------------------------------------------------------
    # After this step, each cell vector sums to 1 (row‑stochastic).
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )  # X_norm shape (n_cells, n_genes)

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection – construct the graph on a reduced gene set
    # ------------------------------------------------------------------
    if hvg_method == "disp":
        hvgs = _select_hvg_dispersion(X_norm, n_hvg)
    else:  # simple variance ranking
        if n_hvg is None or n_hvg >= X_norm.shape[1]:
            hvgs = np.arange(X_norm.shape[1])
        else:
            variances = np.var(X_norm, axis=0)
            hvgs = np.argpartition(-variances, n_hvg - 1)[:n_hvg]

    if verbose:
        print("[magic_denoise]  HVG selection –", hvgs.size, "genes")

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
    diff_op = graph.diff_op  # row‑stochastic diffusion matrix (sparse)

    # ------------------------------------------------------------------
    # 6️⃣  Diffuse the *full* normalised matrix using the weighted average
    # ------------------------------------------------------------------
    data = _diffuse_weighted_average(
        X_norm, diff_op, n_iter=t, weight_decay=diff_weight_decay
    )  # shape (n_cells, n_genes)

    # ------------------------------------------------------------------
    # 7️⃣  Optional blending with the raw normalised matrix (dial back smoothing)
    # ------------------------------------------------------------------
    if blend_alpha != 0.0:
        data = blend_alpha * data + (1.0 - blend_alpha) * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Inverse square‑root transform + restore original per‑cell library size
    # ------------------------------------------------------------------
    data = np.square(data)                     # (√‑space)² → approx counts
    data = data * libsize_sqrt[:, None]        # broadcast per‑cell scaling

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
