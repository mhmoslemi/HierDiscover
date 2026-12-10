# ----------------------------------------------------------------------
#  Enhanced MAGIC‑style denoiser (PBMC benchmark – version 3)
# ----------------------------------------------------------------------
#  The implementation builds on the reference code you supplied and adds
#  the improvements described in the table above.
# ----------------------------------------------------------------------


import numpy as np
import scipy.sparse as sp
import scprep
import graphtools
import scanpy as sc
from sklearn.utils import check_random_state


# ----------------------------------------------------------------------
#  Helper functions (top‑level – required by the rules)
# ----------------------------------------------------------------------


def _select_hvg_dispersion(X_norm, n_hvg, n_bins: int = 20):
    """
    Seurat‑like HVG selection based on mean‑dispersion after the
    √‑VST / library‑size normalisation.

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
    np.ndarray of int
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
    bin_idx = np.digitize(log_means, bin_edges) - 1  # 0‑based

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


def _weighted_diffuse_average_including_self(data, diff_op, n_iter: int,
                                            weight_decay: float = 0.5):
    """
    Diffuse `data` with the diffusion operator `diff_op` and return a
    weighted average of the *t + 1* states 0 … t.  The weight of the i‑th
    state (i = 0 → original) is ``weight_decay**i`` – i.e. the original
    state receives the largest weight.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_features)
        Row‑stochastic matrix that will be diffused.
    diff_op : scipy.sparse.spmatrix, shape (n_cells, n_cells)
        Row‑stochastic diffusion operator.
    n_iter : int
        Number of diffusion steps (t).  The returned matrix is the weighted
        average of the (t + 1) states.
    weight_decay : float, optional (default = 0.5)
        Geometric decay factor for the weights (0 < ≤ 1).

    Returns
    -------
    np.ndarray, shape (n_cells, n_features)
        Weighted‑averaged diffused matrix.
    """
    if n_iter <= 0:
        return data

    # pre‑compute weights  w_i = decay**i  for i = 0 … n_iter
    weights = np.array([weight_decay ** i for i in range(n_iter + 1)],
                       dtype=np.float64)

    cur = data.copy()
    acc = cur * weights[0]          # 0‑step contribution

    for i in range(1, n_iter + 1):
        cur = diff_op.dot(cur)      # one diffusion step
        acc += cur * weights[i]     # weighted accumulation

    return acc / weights.sum()


def _shrink_small_values_power(X, gamma: float = 0.7, thresh: float = 1.0):
    """
    Power‑shrink values that are smaller than ``thresh``.
    For 0 < x < thresh the mapping ``x → x^(1+γ)`` is applied.
    Zeros stay zero.

    Parameters
    ----------
    X : np.ndarray (non‑negative)
    gamma : float, >0
        Strength of shrinkage (exponent = 1 + γ).
    thresh : float, optional (default = 1.0)
        Upper bound for values that are considered “small”.

    Returns
    -------
    np.ndarray, same shape as ``X``.
    """
    X = np.asarray(X, dtype=np.float64, copy=False)
    out = X.copy()

    mask = (X > 0) & (X < thresh)
    out[mask] = np.power(X[mask], 1.0 + gamma)

    return out


def _scale_columns_to_raw(data, raw_counts, clip: float = 8.0,
                         eps: float = 1e-12):
    """
    Rescale each gene so that its column sum matches the original raw
    column sum.  Extreme amplification is prevented by clipping the
    multiplicative factor.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
    raw_counts : np.ndarray, shape (n_cells, n_genes)
    clip : float, optional (default = 8.0)
    eps : float, optional (default = 1e‑12)

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    raw_gene_sum = np.asarray(raw_counts.sum(axis=0)).ravel()
    den_gene_sum = np.asarray(data.sum(axis=0)).ravel()

    scale_factors = raw_gene_sum / (den_gene_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors


def _scale_rows_to_raw(data, raw_counts, clip: float = 5.0,
                       eps: float = 1e-12):
    """
    Rescale each cell (row) so that its total count matches the original
    raw library size of that cell.  Extreme amplification is clipped.

    Parameters
    ----------
    data : np.ndarray, shape (n_cells, n_genes)
    raw_counts : np.ndarray, shape (n_cells, n_genes)
    clip : float, optional (default = 5.0)
    eps : float, optional (default = 1e‑12)

    Returns
    -------
    np.ndarray, same shape as ``data``.
    """
    raw_row_sum = np.asarray(raw_counts.sum(axis=1)).ravel()
    den_row_sum = np.asarray(data.sum(axis=1)).ravel()

    scale_factors = raw_row_sum / (den_row_sum + eps)
    scale_factors = np.clip(scale_factors, 1.0 / clip, clip)

    return data * scale_factors[:, None]


# ----------------------------------------------------------------------
#  Main denoising routine
# ----------------------------------------------------------------------


def magic_denoise(
    X,
    # graph / diffusion hyper‑parameters
    knn=None,
    t=None,
    n_pca=None,
    decay=None,
    knn_max=None,
    random_state=None,
    n_jobs=2,
    # HVG handling
    n_hvg=None,
    hvg_method="disp",
    # diffusion averaging
    weight_decay=0.5,
    blend_alpha=0.05,
    # variance‑stabilising transform
    sqrt_offset=0.5,
    # post‑processing
    scale_columns=True,
    column_scale_clip=8.0,
    scale_cells=True,
    cell_scale_clip=5.0,
    # shrinkage of tiny values
    gamma_shrink=0.7,
    shrink_thresh=1.0,
    # verbosity
    verbose=False,
    **kwargs,
):
    """
    Denoise a raw scRNA‑seq count matrix using a refined MAGIC‑style
    diffusion pipeline.  The implementation incorporates a number of
    proven tricks (weighted averaging, inverse‑VST offset subtraction,
    aggressive small‑value shrinkage, optional column/row rescaling…) that
    improve log‑space MSE while staying safely under the Poisson loss
    constraint.

    Parameters
    ----------
    X : array‑like, shape (n_cells, n_genes)
        Raw integer‑count matrix (dense or sparse).

    knn, t, n_pca, decay, knn_max, random_state, n_jobs
        Graph‑construction / diffusion hyper‑parameters (see
        ``graphtools.Graph``).  Reasonable defaults are chosen automatically.

    n_hvg : int or None
        Number of highly‑variable genes used for graph construction.
        ``None`` → ``min(5000, 0.3·n_genes)`` (but never larger than the
        number of genes).

    hvg_method : {"disp", "var"}
        HVG selection method – “disp” (default) uses the mean‑dispersion
        approach; “var” falls back to pure variance ranking.

    weight_decay : float ∈ (0, 1]
        Geometric decay for the weighted diffusion average (larger →
        more weight on later diffusion steps).

    blend_alpha : float ∈ [0, 1]
        Fraction of the *raw* √‑normalised matrix that is blended back
        into the diffused matrix (performed in √‑space).

    sqrt_offset : float ≥ 0
        Offset added before the √‑VST (``sqrt(x + offset)``) and removed
        after diffusion (``x² - offset``).  ``0.5`` is the classic Anscombe‑like
        choice.

    scale_columns : bool, default True
        Whether to rescale each gene to its original raw column sum
        (clipped by ``column_scale_clip``).

    column_scale_clip : float, default 8.0
        Maximal multiplicative factor used during column‑wise rescaling.

    scale_cells : bool, default True
        Whether to re‑scale each cell to its original raw library size
        (clipped by ``cell_scale_clip``).

    cell_scale_clip : float, default 5.0
        Maximal multiplicative factor used during row‑wise (cell) scaling.

    gamma_shrink, shrink_thresh
        Parameters of the power‑shrinkage applied to very small positive
        values (helps the Poisson loss).

    verbose : bool, default False
        Print progress information.

    Returns
    -------
    denoised_X : np.ndarray, shape (n_cells, n_genes)
        Float (non‑negative) denoised count matrix.
    """
    # ------------------------------------------------------------------
    # 0️⃣  Basic checks & deterministic RNG
    # ------------------------------------------------------------------
    rnd = check_random_state(random_state)

    X_arr = scprep.utils.toarray(X).astype(np.float64, copy=False)  # dense view
    n_cells, n_genes = X_arr.shape

    # ------------------------------------------------------------------
    # 1️⃣  Default hyper‑parameters (tuned for typical PBMC data)
    # ------------------------------------------------------------------
    if knn is None:
        knn = max(10, int(0.02 * n_cells))          # ~2 % of cells
    if knn_max is None:
        knn_max = knn * 3
    if t is None:
        t = 3                                         # three diffusion steps
    if decay is None:
        decay = 0.6
    if n_hvg is None:
        n_hvg = min(5000, int(0.30 * n_genes))       # ~30 % of genes
    if n_pca is None:
        n_pca = min(50, n_hvg)

    if verbose:
        print("[magic_denoise] data shape:", X_arr.shape)
        print("[magic_denoise] hyper‑params → knn:", knn,
              "t:", t, "n_pca:", n_pca, "decay:", decay,
              "weight_decay:", weight_decay,
              "n_hvg:", n_hvg, "hvg_method:", hvg_method)

    # ------------------------------------------------------------------
    # 2️⃣  Variance‑stabilising √‑transform (Anscombe‑like)
    # ------------------------------------------------------------------
    X_sqrt = np.sqrt(X_arr + sqrt_offset)

    # ------------------------------------------------------------------
    # 3️⃣  Library‑size normalisation *in the √‑space*
    # ------------------------------------------------------------------
    # After this step each cell vector sums to 1 (row‑stochastic).
    X_norm, libsize_sqrt = scprep.normalize.library_size_normalize(
        X_sqrt, rescale=1.0, return_library_size=True
    )

    # ------------------------------------------------------------------
    # 4️⃣  HVG selection – only these genes are used for graph construction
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
        print("[magic_denoise] HVG selection –", hvgs.size, "genes used for graph")

    X_graph = X_norm[:, hvgs]

    # ------------------------------------------------------------------
    # 5️⃣  Build the cell‑cell affinity graph (graphtools does an internal PCA)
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
    data = _weighted_diffuse_average_including_self(
        X_norm, diff_op, n_iter=t, weight_decay=weight_decay
    )

    # ------------------------------------------------------------------
    # 7️⃣  Optional blending with the *raw* √‑normalised matrix
    # ------------------------------------------------------------------
    if blend_alpha > 0.0:
        data = (1.0 - blend_alpha) * data + blend_alpha * X_norm

    # ------------------------------------------------------------------
    # 8️⃣  Inverse √‑transform (remove the VST offset)
    # ------------------------------------------------------------------
    data = np.square(data) - sqrt_offset
    # Numerical safety – negative values can appear after subtraction
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 9️⃣  Optional gene‑wise rescaling (preserve original gene totals)
    # ------------------------------------------------------------------
    if scale_columns:
        data = _scale_columns_to_raw(
            data, X_arr, clip=column_scale_clip
        )

    # ------------------------------------------------------------------
    # 🔟  Optional cell‑wise rescaling (preserve original library sizes)
    # ------------------------------------------------------------------
    if scale_cells:
        data = _scale_rows_to_raw(
            data, X_arr, clip=cell_scale_clip
        )

    # ------------------------------------------------------------------
    # 1️⃣1️⃣  Power‑shrinkage of very small positive values (helps Poisson NLL)
    # ------------------------------------------------------------------
    if gamma_shrink > 0.0:
        data = _shrink_small_values_power(
            data, gamma=gamma_shrink, thresh=shrink_thresh
        )

    # ------------------------------------------------------------------
    # 1️⃣2️⃣  Final safety check – enforce non‑negativity
    # ------------------------------------------------------------------
    np.maximum(data, 0.0, out=data)

    # ------------------------------------------------------------------
    # 🏁  Return a dense array with the same shape as the input
    # ------------------------------------------------------------------
    return data
